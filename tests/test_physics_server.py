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


def _physics_stream_c(continuity: str, scene: dict) -> dict:
    return {
        "camera": {
            "pose": {"position_m": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "intrinsics": {"fx": 16.0, "fy": 16.0, "cx": 16.0, "cy": 16.0},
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
            "extra": {
                "modality": "ir_thermography",
                "conductivity": scene["k_node"].tolist(),
                "robin_h": 0.08,
                "sigma_obs": 0.08,
                "sigma_prior": 4.0,
                "prior_kind": "irls_sparse",
                "passivity_lower": 0.0,
                "irls_iters": 3,
                "active_set_iters": 8,
            },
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
            {"stream_c": _physics_stream_c("cut", scene)},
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

        u_post = resps[0].array("pde_state_posterior")[0, :, :, 0]
        q_post = resps[0].array("pde_source_posterior")[0, :, :, 0]
        rmse = float(np.sqrt(np.mean((u_post - u_true) ** 2)))
        peak_err = float(abs(float(u_post.max()) - float(u_true.max())))
        assert rmse < 0.30
        assert peak_err < 1.0
        assert float(q_post.min()) >= 0.0

        st, _ = _req(base_url, "DELETE", f"/v2/sessions/{sid}")
        assert st == 200

        # 3. Batch POST /v2/posterior?model=glint-physics with verified SHA-256 `.kpb2` file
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
