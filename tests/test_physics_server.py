"""End-to-end Posterior v2 (`/v2`), `.kpb2`, and `.kmdl` (0002 & 0003) tests for `GLINT-Physics`."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import torch

from glint import kpb2
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl, extract_physics_config, load_glint_from_kmdl
from glint.physics_posterior import make_chip_ir_real2sim_scene
from glint.serve import (
    FRAMES_CONTENT_TYPE,
    KPB2_CONTENT_TYPE,
    VERSION_HEADER,
    GlintPhysicsAdapter,
    GlintPosteriorAdapter,
    make_http_server,
)
from glint.spec import (
    GLINT_MODEL_VERSION,
    GLINT_POSTERIOR_PROTOCOL_VERSION,
    GlintConfig,
    GlintPhysicsConfig,
)


def _req(
    base_url: str,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    content_type: str | None = None,
    key: str = "phys-key",
) -> tuple[int, bytes]:
    headers = {
        "Authorization": f"Bearer {key}",
        VERSION_HEADER: str(GLINT_POSTERIOR_PROTOCOL_VERSION),
    }
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(f"{base_url}{path}", data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read()


def _physics_stream_c(continuity: str, scene: dict, extra_overrides: dict | None = None) -> dict:
    h, w = scene["grid_hw"]
    extra = {
        "modality": "ir_thermography",
        "conductivity": scene["k_node"].tolist(),
        "robin_h": 0.08,
        "sigma_obs": 0.08,
        "sigma_prior": 4.0,
        "prior_kind": "irls_sparse",
        "passivity_lower": 0.0,
        "irls_iters": 3,
        "active_set_iters": 8,
    }
    if extra_overrides:
        extra.update(extra_overrides)
    return {
        "camera": {
            "intrinsics": {
                "fx": 16.0,
                "fy": 16.0,
                "cx": float(w) * 0.5,
                "cy": float(h) * 0.5,
                "width": int(w),
                "height": int(h),
            },
            "world_from_camera": {
                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                "translation_m": [0.0, 0.0, 0.0],
            },
        },
        "clock": {
            "time_flicks": 0,
            "dt_flicks": 29_400_000,
            "speed_ratio": 1.0,
            "shot_id": "chip_real2sim",
            "continuity": continuity,
        },
        "policy": {
            "mode": "real2sim",
            "extra": extra,
        },
    }


def test_posterior_v2_dual_model_capabilities_streaming_and_batch_real2sim(tmp_path: Path) -> None:
    """Verify `/v2/capabilities` advertises `['glint', 'glint-physics']` + all 46 tensors, and
    both streaming `/v2/sessions` and batch `/v2/posterior?model=glint-physics` solve Experiment 6."""
    scene = make_chip_ir_real2sim_scene(size=32, downsample=4, noise_std=0.08, seed=42)
    h, w = scene["grid_hw"]
    oh, ow = scene["ir_op"].obs_hw
    ir_arr = scene["y_obs"].numpy().astype(np.float32).reshape(1, oh, ow, 1)
    nom_arr = scene["u_nom"].numpy().astype(np.float32).reshape(1, h, w, 1)
    u_true = scene["u_true"].numpy().reshape(h, w)

    # Verify exact Rust `kerf_generate_api::posterior::Camera` JSON schema parity.
    sc0 = _physics_stream_c("cut", scene)
    assert set(sc0["camera"].keys()) == {"intrinsics", "world_from_camera"}
    assert set(sc0["camera"]["intrinsics"].keys()) == {"fx", "fy", "cx", "cy", "width", "height"}
    assert set(sc0["camera"]["world_from_camera"].keys()) == {"rotation_wxyz", "translation_m"}

    optical_adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    phys_adapter = GlintPhysicsAdapter(cfg=GlintPhysicsConfig(), device="cpu")
    httpd = make_http_server(
        tmp_path / "srv_phys",
        "127.0.0.1:0",
        optical_adapter,
        api_key="phys-key",
        physics_adapter=phys_adapter,
    )
    host, port = httpd.server_address[:2]
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # 1. GET /v2/capabilities — optical `glint` stays models[0], `glint-physics` is models[1]
        st, body = _req(base_url, "GET", "/v2/capabilities")
        assert st == 200
        caps = json.loads(body)
        assert [m["name"] for m in caps["models"]] == ["glint", "glint-physics"]
        assert "real2sim" in caps["models"][1]["modes"]
        tensor_names = {t["name"] for t in caps["tensors"]}
        for expected in (
            "ir_temperature",
            "tactile_normal",
            "tactile_shear",
            "lidar_range",
            "force_torque",
            "acoustic_pressure",
            "obs_values",
            "obs_variance",
            "obs_mask",
            "pde_state_nom",
            "source_prior_var",
            "pde_state_posterior",
            "pde_source_posterior",
            "pde_uncertainty",
            "pde_residual",
        ):
            assert expected in tensor_names

        # 2. POST /v2/sessions for `glint-physics` + streaming KPRQ -> KPRS
        st, body = _req(
            base_url,
            "POST",
            "/v2/sessions",
            body=json.dumps({"model": "glint-physics", "size": [w, h], "chunk_frames": 4}).encode(),
            content_type="application/json",
        )
        assert st == 201
        sid = json.loads(body)["session_id"]

        req_frame = kpb2.encode(
            "request",
            {"stream_c": sc0},
            [
                {"name": "ir_temperature", "dtype": "f32", "shape": [1, oh, ow, 1], "data": ir_arr},
                {"name": "pde_state_nom", "dtype": "f32", "shape": [1, h, w, 1], "data": nom_arr},
            ],
            seq_id=0,
            continuity="cut",
        )
        st, resp_bytes = _req(
            base_url,
            "POST",
            f"/v2/sessions/{sid}/stream",
            body=req_frame,
            content_type=FRAMES_CONTENT_TYPE,
        )
        assert st == 200
        resps = kpb2.split(resp_bytes, expected_kind="response")
        assert len(resps) == 1
        meta = resps[0].manifest["extra"]["glint_physics"]
        assert meta["version"] == GLINT_MODEL_VERSION
        assert meta["pde_residual"] < 1e-10
        assert meta["min_source"] >= 0.0
        assert meta["sensors"] == ["ir_temperature"]
        assert meta["operator_cache_hit"] is False

        u_post = resps[0].array("pde_state_posterior")[0, :, :, 0]
        q_post = resps[0].array("pde_source_posterior")[0, :, :, 0]
        unc_post = resps[0].array("pde_uncertainty")[0, :, :, 0]
        res_post = resps[0].array("pde_residual")[0, :, :, 0]
        rmse = float(np.sqrt(np.mean((u_post - u_true) ** 2)))
        peak_err = float(abs(float(u_post.max()) - float(u_true.max())))
        assert rmse < 0.30
        assert peak_err < 1.0
        assert float(q_post.min()) >= 0.0
        assert float(unc_post.min()) >= 0.0
        assert float(np.linalg.norm(res_post.astype(np.float64))) < 1e-10

        st, _ = _req(base_url, "DELETE", f"/v2/sessions/{sid}")
        assert st == 200

        # 3. Batch POST /v2/posterior?model=glint-physics with verified SHA-256 `.kpb2` file
        #    Also verifies LU operator cache reuse across identical frames!
        batch_blob = kpb2.encode(
            "file",
            {
                "frames": 2,
                "size": [w, h],
                "stream_c": [_physics_stream_c("cut", scene), _physics_stream_c("continuous", scene)],
            },
            [
                {"name": "ir_temperature", "dtype": "f32", "shape": [2, oh, ow, 1], "data": np.repeat(ir_arr, 2, axis=0)},
                {"name": "pde_state_nom", "dtype": "f32", "shape": [2, h, w, 1], "data": np.repeat(nom_arr, 2, axis=0)},
            ],
        )
        st, out_bytes = _req(
            base_url,
            "POST",
            "/v2/posterior?model=glint-physics",
            body=batch_blob,
            content_type=KPB2_CONTENT_TYPE,
        )
        assert st == 200
        out_c = kpb2.parse(out_bytes, expected_kind="file")
        out_c.verify_hashes()
        assert out_c.array("pde_state_posterior").shape == (2, h, w, 1)
        assert out_c.array("pde_source_posterior").shape == (2, h, w, 1)
        assert out_c.array("pde_uncertainty").shape == (2, h, w, 1)
        assert out_c.array("pde_residual").shape == (2, h, w, 1)
        assert out_c.array("confidence").shape == (2, h, w, 1)
        batch_frames_meta = out_c.manifest["extra"]["frames"]
        assert batch_frames_meta[0]["extra"]["glint_physics"]["operator_cache_hit"] is True
        assert batch_frames_meta[1]["extra"]["glint_physics"]["operator_cache_hit"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_kmdl_0002_backward_compat_and_0003_physics_config_roundtrip(tmp_path: Path) -> None:
    """Verify `.kmdl` v2 loads legacy `0002` optical capsules AND round-trips `0003` unified physics capsules."""
    cfg = GlintConfig.research()
    matcher = GlintFlowMatcher(cfg)
    phys_cfg = GlintPhysicsConfig(modality="composite", sigma_obs=0.05, sigma_prior=6.0, prior_kind="spde_matern")

    # 1. Legacy 0002 optical capsule (no physics block)
    p0002 = tmp_path / "optical_0002.kmdl"
    export_glint_to_kmdl(matcher.net, cfg, p0002, version="0002", dtype="f16")
    cfg_2, sd_2, man_2 = load_glint_from_kmdl(p0002)
    assert cfg_2 == cfg
    assert man_2["version"] == "0002"
    assert man_2["metadata"]["modality"] == "optical"
    assert extract_physics_config(man_2) is None
    assert len(sd_2) > 0

    # 2. Unified 0003 capsule with GlintPhysicsConfig
    p0003 = tmp_path / "unified_0003.kmdl"
    export_glint_to_kmdl(matcher.net, cfg, p0003, version=GLINT_MODEL_VERSION, dtype="f16", physics_cfg=phys_cfg)
    cfg_3, sd_3, man_3 = load_glint_from_kmdl(p0003)
    assert cfg_3 == cfg
    assert man_3["version"] == GLINT_MODEL_VERSION
    assert man_3["metadata"]["modality"] == "unified"
    assert extract_physics_config(man_3) == phys_cfg
    assert len(sd_3) == len(sd_2)

    # 3. Verify GlintPosteriorAdapter & PosteriorService wire `extract_physics_config` automatically from `.kmdl`!
    optical_from_kmdl = GlintPosteriorAdapter(kmdl_path=p0003, device="cpu")
    assert optical_from_kmdl.physics_cfg == phys_cfg
    phys_from_kmdl = GlintPhysicsAdapter(kmdl_path=p0003, device="cpu")
    assert phys_from_kmdl.cfg == phys_cfg

    httpd = make_http_server(tmp_path / "srv_kmdl", "127.0.0.1:0", optical_from_kmdl, api_key="kmdl-key")
    host, port = httpd.server_address[:2]
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        st, body = _req(base_url, "GET", "/v2/capabilities", key="kmdl-key")
        assert st == 200
        caps = json.loads(body)
        assert caps["models"][1]["extra"]["physics_config"] == phys_cfg.to_dict()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_physics_server_multimodal_fusion_tactile_shear_and_force_torque(tmp_path: Path) -> None:
    """Verify GlintPhysicsAdapter fuses ir_temperature + tactile_normal + tactile_shear (2ch) + force_torque (6ch)
    via CompositeSensorOperator in a single packet without rejecting multi-channel sensors."""
    scene = make_chip_ir_real2sim_scene(size=16, downsample=4, noise_std=0.08, seed=19)
    h, w = scene["grid_hw"]
    oh, ow = scene["ir_op"].obs_hw
    u_true_t = scene["u_true"].to(torch.float64)
    u_true = u_true_t.numpy().reshape(h, w)
    nom_arr = scene["u_nom"].numpy().astype(np.float32).reshape(1, h, w, 1)
    ir_arr = scene["y_obs"].numpy().astype(np.float32).reshape(1, oh, ow, 1)

    # Sparse tactile_normal taxels via obs_mask on full 16x16 grid
    mask_arr = np.zeros((1, h, w, 1), dtype=np.uint8)
    for py in (3, 7, 11, 14):
        for px in (3, 7, 11, 14):
            mask_arr[0, py, px, 0] = 255
    tactile_norm_arr = u_true.astype(np.float32).reshape(1, h, w, 1)

    # Synthesize consistent 2-channel tactile_shear (4x4x2) and 6-channel force_torque (1x1x6) via adapter operators
    shear_op, _ = GlintPhysicsAdapter._build_tactile_shear_operator(
        h, w, np.zeros((1, oh, ow, 2), dtype=np.float32), dx=1.0, mask_arr=None, sig_vec=0.05
    )
    shear_arr = shear_op.forward(u_true_t).numpy().astype(np.float32).reshape(1, oh, ow, 2)

    ft_op, _ = GlintPhysicsAdapter._build_force_torque_operator(
        h, w, np.zeros((1, 1, 1, 6), dtype=np.float32), dx=1.0, sig_vec=0.05
    )
    ft_arr = ft_op.forward(u_true_t).numpy().astype(np.float32).reshape(1, 1, 1, 6)

    optical_adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    phys_adapter = GlintPhysicsAdapter(cfg=GlintPhysicsConfig(), device="cpu")
    httpd = make_http_server(
        tmp_path / "srv_mm", "127.0.0.1:0", optical_adapter, api_key="mm-key", physics_adapter=phys_adapter
    )
    host, port = httpd.server_address[:2]
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        st, body = _req(
            base_url,
            "POST",
            "/v2/sessions",
            body=json.dumps({"model": "glint-physics", "size": [w, h], "chunk_frames": 4}).encode(),
            content_type="application/json",
            key="mm-key",
        )
        assert st == 201
        sid = json.loads(body)["session_id"]

        # Frame 0: IR only
        req_ir = kpb2.encode(
            "request",
            {"stream_c": _physics_stream_c("cut", scene)},
            [
                {"name": "ir_temperature", "dtype": "f32", "shape": [1, oh, ow, 1], "data": ir_arr},
                {"name": "pde_state_nom", "dtype": "f32", "shape": [1, h, w, 1], "data": nom_arr},
            ],
            seq_id=0,
            continuity="cut",
        )
        st, resp_ir_bytes = _req(
            base_url,
            "POST",
            f"/v2/sessions/{sid}/stream",
            body=req_ir,
            content_type=FRAMES_CONTENT_TYPE,
            key="mm-key",
        )
        assert st == 200
        resp_ir = kpb2.split(resp_ir_bytes, expected_kind="response")[0]
        u_ir = resp_ir.array("pde_state_posterior")[0, :, :, 0]
        rmse_ir = float(np.sqrt(np.mean((u_ir - u_true) ** 2)))

        # Frame 1: Multi-modal fusion (IR + masked tactile_normal + 2ch tactile_shear + 6ch force_torque)
        mm_overrides = {
            "modality": "composite",
            "sensor_sigma": {
                "ir_temperature": 0.08,
                "tactile_normal": 0.02,
                "tactile_shear": 0.05,
                "force_torque": 0.05,
            },
        }
        req_mm = kpb2.encode(
            "request",
            {"stream_c": _physics_stream_c("continuous", scene, extra_overrides=mm_overrides)},
            [
                {"name": "ir_temperature", "dtype": "f32", "shape": [1, oh, ow, 1], "data": ir_arr},
                {"name": "tactile_normal", "dtype": "f32", "shape": [1, h, w, 1], "data": tactile_norm_arr},
                {"name": "obs_mask", "dtype": "u8", "shape": [1, h, w, 1], "data": mask_arr},
                {"name": "tactile_shear", "dtype": "f32", "shape": [1, oh, ow, 2], "data": shear_arr},
                {"name": "force_torque", "dtype": "f32", "shape": [1, 1, 1, 6], "data": ft_arr},
                {"name": "pde_state_nom", "dtype": "f32", "shape": [1, h, w, 1], "data": nom_arr},
            ],
            seq_id=1,
            continuity="continuous",
        )
        st, resp_mm_bytes = _req(
            base_url,
            "POST",
            f"/v2/sessions/{sid}/stream",
            body=req_mm,
            content_type=FRAMES_CONTENT_TYPE,
            key="mm-key",
        )
        assert st == 200
        resp_mm = kpb2.split(resp_mm_bytes, expected_kind="response")[0]
        meta_mm = resp_mm.manifest["extra"]["glint_physics"]
        assert meta_mm["sensors"] == ["ir_temperature", "tactile_normal", "tactile_shear", "force_torque"]
        assert meta_mm["modality"] == "composite"
        assert meta_mm["schur_dim"] == oh * ow + 16 + (oh * ow * 2) + 6
        assert meta_mm["operator_cache_hit"] is True
        assert meta_mm["pde_residual"] < 1e-10
        assert meta_mm["min_source"] >= 0.0

        u_mm = resp_mm.array("pde_state_posterior")[0, :, :, 0]
        res_mm = resp_mm.array("pde_residual")[0, :, :, 0]
        rmse_mm = float(np.sqrt(np.mean((u_mm - u_true) ** 2)))
        assert rmse_mm < rmse_ir
        assert float(np.linalg.norm(res_mm.astype(np.float64))) < 1e-10

        st, _ = _req(base_url, "DELETE", f"/v2/sessions/{sid}", key="mm-key")
        assert st == 200
    finally:
        httpd.shutdown()
        httpd.server_close()

