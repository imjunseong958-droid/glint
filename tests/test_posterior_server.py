"""End-to-end Posterior v2 (`/v2`) HTTP wire protocol tests for GLINT 0001."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from glint import kpb2
from glint.serve import (
    FRAMES_CONTENT_TYPE,
    KPB2_CONTENT_TYPE,
    VERSION_HEADER,
    GlintPosteriorAdapter,
    make_http_server,
)
from glint.spec import GLINT_POSTERIOR_PROTOCOL_VERSION, GlintConfig


def _req(
    base_url: str,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    content_type: str | None = None,
    key: str = "test-key",
) -> tuple[int, bytes, dict[str, str]]:
    headers = {
        "Authorization": f"Bearer {key}",
        VERSION_HEADER: str(GLINT_POSTERIOR_PROTOCOL_VERSION),
    }
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(f"{base_url}{path}", data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read(), dict(resp.headers.items())


def _stream_c(continuity: str, paired_refs: list[dict] | None = None) -> dict:
    return {
        "camera": {
            "pose": {"position_m": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "intrinsics": {"fx": 16.0, "fy": 16.0, "cx": 8.0, "cy": 8.0},
        },
        "clock": {
            "time_flicks": 0,
            "dt_flicks": 29_400_000,
            "speed_ratio": 1.0,
            "shot_id": "s1",
            "continuity": continuity,
        },
        "lighting": {"lights": []},
        "entities": [{"inst_id": 1}],
        "paired_refs": paired_refs or [],
        "policy": {
            "mode": "forward",
            "preserve_observed_min_precision": 5.0,
            "use_metric_nyquist_gating": True,
            "glint_nfe": 2,
        },
    }


def test_posterior_v2_http_session_slabs_paired_refs_and_batch(tmp_path: Path) -> None:
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    httpd = make_http_server(tmp_path / "srv", "127.0.0.1:0", adapter, api_key="test-key")
    host, port = httpd.server_address[:2]
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # 1. GET /v2/capabilities
        st, body, _ = _req(base_url, "GET", "/v2/capabilities")
        assert st == 200
        caps = json.loads(body)
        assert caps["posterior"] == 2
        assert caps["models"][0]["name"] == "glint"

        # 2. PUT /v2/slabs/{sha256} for paired_ref (ref_rgb + ref_canonical_xyz + ref_mask)
        w, h = 16, 16
        ref_rgb = np.full((1, h, w, 3), 0.75, dtype=np.float16)
        ref_xyz = np.zeros((1, h, w, 3), dtype=np.float32)
        ref_mask = np.full((1, h, w, 1), 255, dtype=np.uint8)
        raw_rgb = kpb2.pack_array("f16", ref_rgb)
        raw_xyz = kpb2.pack_array("f32", ref_xyz)
        raw_mask = kpb2.pack_array("u8", ref_mask)
        sha_rgb = kpb2.sha256_hex(raw_rgb)
        sha_xyz = kpb2.sha256_hex(raw_xyz)
        sha_mask = kpb2.sha256_hex(raw_mask)
        for sha, raw in ((sha_rgb, raw_rgb), (sha_xyz, raw_xyz), (sha_mask, raw_mask)):
            st, _, _ = _req(base_url, "PUT", f"/v2/slabs/{sha}", body=raw, content_type="application/octet-stream")
            assert st == 201
            st, _, _ = _req(base_url, "HEAD", f"/v2/slabs/{sha}")
            assert st == 200

        pref = {
            "entity_id": 1,
            "size": [w, h],
            "ref_rgb": sha_rgb,
            "ref_canonical_xyz": sha_xyz,
            "ref_mask": sha_mask,
        }

        # 3. POST /v2/sessions
        st, body, _ = _req(
            base_url,
            "POST",
            "/v2/sessions",
            body=json.dumps({"model": "glint", "size": [w, h], "chunk_frames": 4, "paired_refs": [pref]}).encode(),
            content_type="application/json",
        )
        assert st == 201
        sid = json.loads(body)["session_id"]

        # 4. Stream 2 frames (frame 0 cut, frame 1 continuous) with hard-locked left half!
        direct = np.full((1, h, w, 3), 0.2, dtype=np.float16)
        footage = np.full((1, h, w, 3), 0.9, dtype=np.float16)
        precision = np.zeros((1, h, w, 1), dtype=np.float32)
        precision[:, :, : w // 2, :] = 10.0  # hard observed left half
        aniso = np.zeros((1, h, w, 3), dtype=np.float16)
        aniso[:, :, :, 0] = 1.0
        aniso[:, :, :, 2] = 1.0
        canon = np.zeros((1, h, w, 3), dtype=np.float32)
        ent = np.ones((1, h, w, 1), dtype=np.uint32)

        def make_frame(seq_id: int, cont: str) -> bytes:
            return kpb2.encode(
                "request",
                {"stream_c": _stream_c(cont, [pref])},
                [
                    {"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3], "data": direct},
                    {"name": "footage_rgb", "dtype": "f16", "shape": [1, h, w, 3], "data": footage},
                    {"name": "precision", "dtype": "f32", "shape": [1, h, w, 1], "data": precision},
                    {"name": "anisotropy", "dtype": "f16", "shape": [1, h, w, 3], "data": aniso},
                    {"name": "canonical_xyz", "dtype": "f32", "shape": [1, h, w, 3], "data": canon},
                    {"name": "entity_id", "dtype": "u32", "shape": [1, h, w, 1], "data": ent},
                ],
                seq_id=seq_id,
                continuity=cont,
            )

        req_body = make_frame(0, "cut") + make_frame(1, "continuous")
        st, resp_body, _ = _req(
            base_url,
            "POST",
            f"/v2/sessions/{sid}/stream",
            body=req_body,
            content_type=FRAMES_CONTENT_TYPE,
        )
        assert st == 200
        responses = kpb2.split(resp_body, expected_kind="response")
        assert len(responses) == 2
        for idx, resp in enumerate(responses):
            assert resp.seq_id == idx
            assert resp.manifest["observed_consistency_rms"] == 0.0
            assert resp.manifest["extra"]["glint"]["paired_refs_used"] == 1
            out_rgb = resp.array("hdr_linear_rgb")
            # Bit-exact observed lock on left half!
            assert np.array_equal(out_rgb[:, :, : w // 2, :].view(np.uint16), footage[:, :, : w // 2, :].view(np.uint16))

        # 5. DELETE /v2/sessions/{id}
        st, body, _ = _req(base_url, "DELETE", f"/v2/sessions/{sid}")
        assert st == 200
        assert json.loads(body)["frames"] == 2

        # 6. POST /v2/posterior batch `.kpb2` file
        batch_file = kpb2.encode(
            "file",
            {"frames": 2, "size": [w, h], "stream_c": [_stream_c("cut"), _stream_c("continuous")]},
            [
                {"name": "direct_radiance", "dtype": "f16", "shape": [2, h, w, 3], "data": np.repeat(direct, 2, axis=0)},
                {"name": "footage_rgb", "dtype": "f16", "shape": [2, h, w, 3], "data": np.repeat(footage, 2, axis=0)},
                {"name": "precision", "dtype": "f32", "shape": [2, h, w, 1], "data": np.repeat(precision, 2, axis=0)},
            ],
        )
        st, out_file_bytes, _ = _req(
            base_url, "POST", "/v2/posterior?model=glint", body=batch_file, content_type=KPB2_CONTENT_TYPE
        )
        assert st == 200
        out_c = kpb2.parse(out_file_bytes, expected_kind="file")
        assert out_c.array("hdr_linear_rgb").shape == (2, h, w, 3)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_posterior_v2_security_failfast_and_f32_footage_hardening(tmp_path: Path) -> None:
    """Verify explicit missing .kmdl fails fast, f32 footage hard-lock works, and malformed HTTP requests return clean 400/401."""
    # 1. Explicit non-existent .kmdl path must raise FileNotFoundError (never silently load untrained weights)
    with pytest.raises(FileNotFoundError):
        GlintPosteriorAdapter(kmdl_path=tmp_path / "does_not_exist.kmdl", device="cpu")

    # 2. f32 footage_rgb hard-lock must work cleanly without assuming f16 wire dtype
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    w, h = 16, 16
    direct = np.full((1, h, w, 3), 0.25, dtype=np.float16)
    footage_f32 = np.full((1, h, w, 3), 1.5, dtype=np.float32)
    precision = np.full((1, h, w, 1), 10.0, dtype=np.float32)
    tensors = {
        "direct_radiance": ({"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack_array("f16", direct)),
        "footage_rgb": ({"name": "footage_rgb", "dtype": "f32", "shape": [1, h, w, 3]}, kpb2.pack_array("f32", footage_f32)),
        "precision": ({"name": "precision", "dtype": "f32", "shape": [1, h, w, 1]}, kpb2.pack_array("f32", precision)),
    }
    outputs, rms, _ = adapter.step(adapter.new_state(), _stream_c("cut"), "cut", (w, h), tensors)
    assert rms == 0.0
    out_rgb = kpb2.unpack_array("f16", outputs[0]["data"], [1, h, w, 3])
    assert np.allclose(out_rgb.astype(np.float32), 1.5, atol=1e-3)

    # 3. HTTP server rejects bad auth (401) and malformed session/batch manifests (400 JSON, no crash)
    httpd = make_http_server(tmp_path / "srv2", "127.0.0.1:0", adapter, api_key="secret-token")
    host, port = httpd.server_address[:2]
    base_url = f"http://{host}:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_auth:
            _req(base_url, "GET", "/v2/capabilities", key="wrong-token")
        assert exc_auth.value.code == 401

        with pytest.raises(urllib.error.HTTPError) as exc_ref:
            _req(
                base_url,
                "POST",
                "/v2/sessions",
                body=json.dumps({
                    "model": "glint",
                    "size": [16, 16],
                    "chunk_frames": 1,
                    "paired_refs": [{"size": [0, 0]}],
                }).encode(),
                content_type="application/json",
                key="secret-token",
            )
        assert exc_ref.value.code == 400

        bad_batch = kpb2.encode(
            "file",
            {"frames": 1, "size": [w, h], "stream_c": [{"camera": {}}]},
            [{"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3], "data": direct}],
        )
        with pytest.raises(urllib.error.HTTPError) as exc_batch:
            _req(
                base_url,
                "POST",
                "/v2/posterior?model=glint",
                body=bad_batch,
                content_type=KPB2_CONTENT_TYPE,
                key="secret-token",
            )
        assert exc_batch.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_posterior_v2_batch_holdout_anisotropy_normalization_and_noise_flush(tmp_path: Path) -> None:
    """Verify PosteriorService.run_batch auto-normalizes Kerf holdout `G = sum(w J^T J)` by precision
    and GlintPosteriorAdapter tracks and flushes Lagrangian `raw_noise` cleanly on `cut`."""
    from glint.serve import PosteriorService

    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    service = PosteriorService(tmp_path / "srv_holdout", adapter)
    w, h = 18, 12
    w1, w2 = w // 3, (2 * w) // 3

    direct = np.full((2, h, w, 3), 0.3, dtype=np.float16)
    footage = np.zeros((2, h, w, 3), dtype=np.float16)
    footage[:, :, w1:, :] = 0.8
    prec = np.zeros((2, h, w, 1), dtype=np.float32)
    prec[:, :, w1:, :] = 10.0
    aniso = np.zeros((2, h, w, 3), dtype=np.float16)
    # Kerf additive natural-parameter convention:
    #   [0:w1]  unobserved: (0, 0, 0)
    #   [w1:w2] stretched:  10 * diag(0.25, 1.0) = (2.5, 0, 10)
    #   [w2:w]  well-samp:  10 * diag(1.0, 1.0)  = (10, 0, 10)
    aniso[:, :, w1:w2, 0] = 2.5
    aniso[:, :, w1:w2, 2] = 10.0
    aniso[:, :, w2:, 0] = 10.0
    aniso[:, :, w2:, 2] = 10.0

    batch_blob = kpb2.encode(
        "file",
        {
            "frames": 2,
            "size": [w, h],
            "stream_c": [_stream_c("cut"), _stream_c("continuous")],
            "cross_time_holdout": {"observation_version": 1, "targets": [{"frame": 0}, {"frame": 1}]},
        },
        [
            {"name": "direct_radiance", "dtype": "f16", "shape": [2, h, w, 3], "data": direct},
            {"name": "footage_rgb", "dtype": "f16", "shape": [2, h, w, 3], "data": footage},
            {"name": "precision", "dtype": "f32", "shape": [2, h, w, 1], "data": prec},
            {"name": "anisotropy", "dtype": "f16", "shape": [2, h, w, 3], "data": aniso},
        ],
    )
    out_bytes = service.run_batch(batch_blob)
    out_c = kpb2.parse(out_bytes, expected_kind="file")
    frame_meta = out_c.manifest["extra"]["frames"]
    # Only the middle third [w1:w2] is observed AND sub-Nyquist; right third [w2:w] is hard-locked!
    expected_sub_px = h * (w2 - w1)
    expected_lock_px = h * (w - w2)
    for fm in frame_meta:
        assert fm["observed_consistency_rms"] == 0.0
        assert fm["extra"]["glint"]["preserved_pixels"] == expected_lock_px
        assert fm["extra"]["glint"]["base"]["nyquist_gated_pixels"] == expected_sub_px

    # Verify adapter tracks raw_noise on continuous frames and resets cleanly on cut.
    state = adapter.new_state()
    frame_tensors = {
        "direct_radiance": ({"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3]}, kpb2.pack_array("f16", direct[:1])),
    }
    adapter.step(state, _stream_c("cut"), "cut", (w, h), frame_tensors)
    assert state["raw_noise"] is not None
    first_noise = state["raw_noise"][0].clone()
    adapter.step(state, _stream_c("continuous"), "continuous", (w, h), frame_tensors)
    assert state["raw_noise"] is not None
    # With zero motion and zero disocclusion, Lagrangian raw_noise stays locked across continuous frames.
    assert state["raw_noise"][0].shape == first_noise.shape
    assert np.allclose(state["raw_noise"][0].cpu().numpy(), first_noise.cpu().numpy())
    # On cut, raw_noise is flushed and re-sampled fresh!
    adapter.step(state, _stream_c("cut"), "cut", (w, h), frame_tensors)
    assert not np.allclose(state["raw_noise"][0].cpu().numpy(), first_noise.cpu().numpy())


@pytest.mark.parametrize("mode", ["forward", "harmonize"])
def test_served_frames_get_the_input_the_net_is_trained_on(monkeypatch, mode) -> None:
    """Every frame of a stream, not only the first, is conditioned as `_prepare_step_inputs` does."""
    import glint.serve as serve
    from glint.data import make_synthetic_sequence
    from glint.spec import MODE_TO_ID
    from glint.train import _prepare_step_inputs

    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    # A net that changes nothing is not held to the footage after it, as a trained one is.
    with torch.no_grad():
        adapter.matcher.net.out_proj.weight.fill_(1e-4)
    seen: list[torch.Tensor] = []
    pack = serve.pack_conditioning_tensors

    def spy(*args, **kwargs):
        seen.append(pack(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(serve, "pack_conditioning_tensors", spy)
    # The settings only GLINT knows come in `policy.extra`, where Kerf puts them.
    policy = {
        "mode": mode,
        "preserve_observed_min_precision": 5.0,
        "extra": {"y_obs_already_filtered": True, "glint_nfe": 1},
    }
    state = adapter.new_state()
    seed = {"forward": 0, "harmonize": 2}[mode]
    for frame in make_synthetic_sequence(4, 48, 48, seed=seed, rich_hdr=True):
        assert int(frame["mode_id"]) == MODE_TO_ID[mode]
        _, target, trained, gates = _prepare_step_inputs(adapter.matcher, frame, torch.device("cpu"))
        tensors = {}
        for name, value in frame.items():
            spec = kpb2.SPEC.get(name)
            if spec is None or name == "target_rgb" or not isinstance(value, torch.Tensor):
                continue
            array = value.permute(0, 2, 3, 1).numpy()
            entry = {"name": name, "dtype": spec["dtype"], "shape": list(array.shape)}
            tensors[name] = (entry, kpb2.pack_array(spec["dtype"], array))
        made, _, said = adapter.step(state, {"policy": policy}, frame["continuity"], (48, 48), tensors)
        assert said["glint"]["nfe"] == 1
        # Stretched footage is answered with the light that is in its target.
        rgb = np.frombuffer(made[0]["data"], "<f2").astype(np.float32).reshape(1, 48, 48, 3)
        low = [
            adapter.matcher.projector.apply_ewa(x, gates["ewa_weights"], gates["gather_indices"])
            for x in (torch.from_numpy(rgb).permute(0, 3, 1, 2), target)
        ]
        inner = torch.zeros_like(gates["sub_nyquist"])
        inner[:, :, 4:-4, 20:28] = True
        there = (gates["sub_nyquist"] & inner).expand_as(target)
        off = ((low[0] - low[1]).abs() / low[1].clamp(min=0.05))[there]
        assert there.any() and off.mean().item() < 0.01
        # Tensors travel as f16, so they agree to its rounding.
        assert (seen[-1] - trained).abs().max().item() < 5e-3


def test_a_frame_of_kerf_moves_the_memory_and_a_cut_is_not_all_uncovered(monkeypatch, tmp_path) -> None:
    """Kerf's `motion_bwd` and `disocclusion`: NaN and 1 at a first frame, and then real."""
    import glint.serve as serve
    from glint.data import Kpb2SequenceDataset
    from glint.model import warp_feature_backward

    w, h = 16, 8
    ramp = np.broadcast_to(np.linspace(0.2, 0.9, w, dtype=np.float32)[None, :, None], (h, w, 3))
    direct = np.stack([ramp, np.roll(ramp, 2, axis=1)]).astype(np.float16)
    motion = np.full((2, h, w, 2), np.nan, dtype=np.float16)
    motion[1] = (-2.0, 0.0)
    uncovered = np.ones((2, h, w, 1), dtype=np.float16)
    uncovered[1] = 0.0
    uncovered[1, :, :2] = 1.0
    arrays = {"direct_radiance": direct, "motion_bwd": motion, "disocclusion": uncovered}
    path = tmp_path / "moving.kpb2"
    path.write_bytes(
        kpb2.encode(
            "file",
            {"frames": 2, "size": [w, h], "stream_c": [_stream_c("seek"), _stream_c("continuous")]},
            [
                {"name": name, "dtype": "f16", "shape": list(array.shape), "data": array}
                for name, array in arrays.items()
            ],
        )
    )
    first, then = Kpb2SequenceDataset([path])[0]
    assert float(first["disocclusion"].abs().max()) == 0.0
    assert torch.equal(then["disocclusion"][0, 0, :, :2], torch.ones(h, 2))
    moved = warp_feature_backward(first["direct_radiance"], then["motion_bwd"], then["disocclusion"])
    assert torch.allclose(moved[..., 2:], then["direct_radiance"][..., 2:], atol=1e-3)
    assert float(moved[..., :2].abs().max()) == 0.0

    # The server tells the net what the file reader does, and moves its memory as far.
    told: list[torch.Tensor | None] = []
    warps: list[tuple[torch.Tensor, torch.Tensor]] = []
    pack, warp = serve.pack_conditioning_tensors, serve.warp_feature_backward
    monkeypatch.setattr(
        serve,
        "pack_conditioning_tensors",
        lambda *args, **kwargs: (told.append(kwargs["disocclusion"]), pack(*args, **kwargs))[1],
    )
    monkeypatch.setattr(
        serve,
        "warp_feature_backward",
        lambda mem, by, new: (warps.append((by, new)), warp(mem, by, new))[1],
    )
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    state = adapter.new_state()
    for t, continuity in enumerate(("seek", "continuous")):
        frame = {
            name: (
                {"name": name, "dtype": "f16", "shape": [1, *array.shape[1:]]},
                kpb2.pack_array("f16", array[t : t + 1]),
            )
            for name, array in arrays.items()
        }
        adapter.step(state, _stream_c(continuity), continuity, (w, h), frame)
    assert told[0] is None and torch.equal(told[1], then["disocclusion"])
    assert len(warps) == 1 and torch.equal(warps[0][0], then["motion_bwd"])


@pytest.mark.parametrize("least", [2.2250738585072014e-308, 0.5])
def test_only_what_was_filmed_is_kept_at_the_least_precision_kerf_can_ask(least: float) -> None:
    """Kerf's `EVERY_OBSERVED_PIXEL` is the least f64 above 0, which an f32 rounds to 0."""
    w, h = 16, 8
    drawn = np.full((1, h, w, 3), 0.2, dtype=np.float16)
    footage = np.full((1, h, w, 3), 0.9, dtype=np.float16)
    precision = np.zeros((1, h, w, 1), dtype=np.float32)  # 0 where a mesh is over the footage.
    precision[:, :, : w // 2] = 1.0
    tensors = {
        name: (
            {"name": name, "dtype": dtype, "shape": list(array.shape)},
            kpb2.pack_array(dtype, array),
        )
        for name, dtype, array in (
            ("direct_radiance", "f16", drawn),
            ("footage_rgb", "f16", footage),
            ("precision", "f32", precision),
        )
    }
    stream_c = {"policy": {"mode": "forward", "preserve_observed_min_precision": least}}
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    made, _, said = adapter.step(adapter.new_state(), stream_c, "cut", (w, h), tensors)
    assert said["glint"]["preserved_pixels"] == h * w // 2
    rgb = np.frombuffer(made[0]["data"], "<f2").reshape(1, h, w, 3)
    assert np.array_equal(rgb[:, :, : w // 2], footage[:, :, : w // 2])
    # What the engine drew there is still there.
    assert np.abs(rgb[:, :, w // 2 + 2 :].astype(np.float32) - 0.2).max() < 0.1


@pytest.mark.parametrize("mode", ["forward", "relight", "harmonize", "complete"])
def test_nothing_is_made_where_the_engine_drew_nothing(mode: str) -> None:
    """A sky with no surface, light or footage comes back as it was sent, whatever the net says.

    Smoke in front of it is something, and so is footage; and a model asked to complete a frame
    may fill it.
    """
    torch.manual_seed(0)
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.sized(8), device="cpu")
    net = adapter.matcher.net
    torch.nn.init.normal_(net.out_proj.weight, std=0.05)
    torch.nn.init.constant_(net.out_proj.bias, 0.3)
    side = 32
    ground, smoke, film = slice(16, None), (slice(4, 8), slice(4, 8)), (slice(4, 8), slice(20, 24))
    depth = np.full((1, side, side, 1), np.inf, np.float32)
    depth[0, ground] = 2.0
    direct = np.zeros((1, side, side, 3), np.float16)
    direct[0, ground] = 0.5
    volume, footage = np.zeros_like(direct), np.zeros_like(direct)
    volume[0][smoke] = 0.2
    footage[0][film] = 0.4
    alpha = (footage[..., :1] > 0).astype(np.float16)
    sent = {
        "direct_radiance": ("f16", direct),
        "volume_radiance": ("f16", volume),
        "depth": ("f32", depth),
        "footage_rgb": ("f16", footage),
        "footage_alpha": ("f16", alpha),
    }
    stream_c = _stream_c("seek")
    stream_c["policy"] = {"mode": mode}
    tensors = {
        name: ({"name": name, "dtype": dtype, "shape": list(data.shape)}, kpb2.pack_array(dtype, data))
        for name, (dtype, data) in sent.items()
    }
    outputs, _, _ = adapter.step(adapter.new_state(), stream_c, "seek", (side, side), tensors)
    made = np.frombuffer(outputs[0]["data"], np.float16).reshape(side, side, 3)
    nothing = np.ones((side, side), bool)
    nothing[ground] = nothing[smoke] = nothing[film] = False
    assert made[ground].any() and not np.array_equal(made[ground], direct[0, ground])
    assert not np.array_equal(made[smoke], volume[0][smoke])
    assert made[nothing].any() == (mode == "complete")
