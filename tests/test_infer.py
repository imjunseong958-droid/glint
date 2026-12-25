"""Pure in-process GLINT optical inference & `.gpb2` offline batch tests (zero HTTP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from glint import gpb2
from glint.infer import GlintPosteriorAdapter
from glint.spec import GlintConfig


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


def test_adapter_missing_gmdl_failfast_and_f32_footage_lock(tmp_path: Path) -> None:
    """Explicit missing `.gmdl` fails fast and f32 `footage_rgb` hard-lock works cleanly."""
    with pytest.raises(FileNotFoundError):
        GlintPosteriorAdapter(gmdl_path=tmp_path / "does_not_exist.gmdl", device="cpu")

    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    w, h = 16, 16
    direct = np.full((1, h, w, 3), 0.25, dtype=np.float16)
    footage_f32 = np.full((1, h, w, 3), 1.5, dtype=np.float32)
    precision = np.full((1, h, w, 1), 10.0, dtype=np.float32)
    tensors = {
        "direct_radiance": ({"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3]}, gpb2.pack_array("f16", direct)),
        "footage_rgb": ({"name": "footage_rgb", "dtype": "f32", "shape": [1, h, w, 3]}, gpb2.pack_array("f32", footage_f32)),
        "precision": ({"name": "precision", "dtype": "f32", "shape": [1, h, w, 1]}, gpb2.pack_array("f32", precision)),
    }
    outputs, rms, _ = adapter.step(adapter.new_state(), _stream_c("cut"), "cut", (w, h), tensors)
    assert rms == 0.0
    out_rgb = gpb2.unpack_array("f16", outputs[0]["data"], [1, h, w, 3])
    assert np.allclose(out_rgb.astype(np.float32), 1.5, atol=1e-3)


def test_gpb2_batch_holdout_anisotropy_normalization_and_noise_flush() -> None:
    """`run_gpb2_file` auto-normalizes Gauge holdout `G = sum(w J^T J)` by precision
    and `GlintPosteriorAdapter` tracks and flushes Lagrangian `raw_noise` cleanly on `cut`."""
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    w, h = 18, 12
    w1, w2 = w // 3, (2 * w) // 3

    direct = np.full((2, h, w, 3), 0.3, dtype=np.float16)
    footage = np.zeros((2, h, w, 3), dtype=np.float16)
    footage[:, :, w1:, :] = 0.8
    prec = np.zeros((2, h, w, 1), dtype=np.float32)
    prec[:, :, w1:, :] = 10.0
    aniso = np.zeros((2, h, w, 3), dtype=np.float16)
    # Gauge additive natural-parameter convention:
    #   [0:w1]  unobserved: (0, 0, 0)
    #   [w1:w2] stretched:  10 * diag(0.25, 1.0) = (2.5, 0, 10)
    #   [w2:w]  well-samp:  10 * diag(1.0, 1.0)  = (10, 0, 10)
    aniso[:, :, w1:w2, 0] = 2.5
    aniso[:, :, w1:w2, 2] = 10.0
    aniso[:, :, w2:, 0] = 10.0
    aniso[:, :, w2:, 2] = 10.0

    batch_blob = gpb2.encode(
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
    out_bytes = adapter.run_gpb2_file(batch_blob)
    out_c = gpb2.parse(out_bytes, expected_kind="file")
    frame_meta = out_c.manifest["extra"]["frames"]
    expected_sub_px = h * (w2 - w1)
    expected_lock_px = h * (w - w2)
    for fm in frame_meta:
        assert fm["observed_consistency_rms"] == 0.0
        assert fm["extra"]["glint"]["preserved_pixels"] == expected_lock_px
        assert fm["extra"]["glint"]["base"]["nyquist_gated_pixels"] == expected_sub_px

    # Verify adapter tracks raw_noise on continuous frames and resets cleanly on cut.
    state = adapter.new_state()
    frame_tensors = {
        "direct_radiance": ({"name": "direct_radiance", "dtype": "f16", "shape": [1, h, w, 3]}, gpb2.pack_array("f16", direct[:1])),
    }
    adapter.step(state, _stream_c("cut"), "cut", (w, h), frame_tensors)
    assert state["raw_noise"] is not None
    first_noise = state["raw_noise"][0].clone()
    adapter.step(state, _stream_c("continuous"), "continuous", (w, h), frame_tensors)
    assert state["raw_noise"] is not None
    assert state["raw_noise"][0].shape == first_noise.shape
    assert np.allclose(state["raw_noise"][0].cpu().numpy(), first_noise.cpu().numpy())
    adapter.step(state, _stream_c("cut"), "cut", (w, h), frame_tensors)
    assert not np.allclose(state["raw_noise"][0].cpu().numpy(), first_noise.cpu().numpy())


@pytest.mark.parametrize("mode", ["forward", "harmonize"])
def test_inferred_frames_get_the_input_the_net_is_trained_on(monkeypatch, mode) -> None:
    """Every frame of a stream, not only the first, is conditioned as `_prepare_step_inputs` does."""
    import glint.infer as infer
    from glint.data import make_synthetic_sequence
    from glint.spec import MODE_TO_ID
    from glint.train import _prepare_step_inputs

    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    with torch.no_grad():
        adapter.matcher.net.out_proj.weight.fill_(1e-4)
    seen: list[torch.Tensor] = []
    pack = infer.pack_conditioning_tensors

    def spy(*args, **kwargs):
        seen.append(pack(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(infer, "pack_conditioning_tensors", spy)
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
            spec = gpb2.SPEC.get(name)
            if spec is None or name == "target_rgb" or not isinstance(value, torch.Tensor):
                continue
            array = value.permute(0, 2, 3, 1).numpy()
            entry = {"name": name, "dtype": spec["dtype"], "shape": list(array.shape)}
            tensors[name] = (entry, gpb2.pack_array(spec["dtype"], array))
        made, _, said = adapter.step(state, {"policy": policy}, frame["continuity"], (48, 48), tensors)
        assert said["glint"]["nfe"] == 1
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
        assert (seen[-1] - trained).abs().max().item() < 5e-3


def test_a_frame_of_gauge_moves_the_memory_and_a_cut_is_not_all_uncovered(monkeypatch, tmp_path) -> None:
    """Gauge's `motion_bwd` and `disocclusion`: NaN and 1 at a first frame, and then real."""
    import glint.infer as infer
    from glint.data import Gpb2SequenceDataset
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
    path = tmp_path / "moving.gpb2"
    path.write_bytes(
        gpb2.encode(
            "file",
            {"frames": 2, "size": [w, h], "stream_c": [_stream_c("seek"), _stream_c("continuous")]},
            [
                {"name": name, "dtype": "f16", "shape": list(array.shape), "data": array}
                for name, array in arrays.items()
            ],
        )
    )
    first, then = Gpb2SequenceDataset([path])[0]
    assert float(first["disocclusion"].abs().max()) == 0.0
    assert torch.equal(then["disocclusion"][0, 0, :, :2], torch.ones(h, 2))
    moved = warp_feature_backward(first["direct_radiance"], then["motion_bwd"], then["disocclusion"])
    assert torch.allclose(moved[..., 2:], then["direct_radiance"][..., 2:], atol=1e-3)
    assert float(moved[..., :2].abs().max()) == 0.0

    told: list[torch.Tensor | None] = []
    warps: list[tuple[torch.Tensor, torch.Tensor]] = []
    pack, warp = infer.pack_conditioning_tensors, infer.warp_feature_backward
    monkeypatch.setattr(
        infer,
        "pack_conditioning_tensors",
        lambda *args, **kwargs: (told.append(kwargs["disocclusion"]), pack(*args, **kwargs))[1],
    )
    monkeypatch.setattr(
        infer,
        "warp_feature_backward",
        lambda mem, by, new: (warps.append((by, new)), warp(mem, by, new))[1],
    )
    adapter = GlintPosteriorAdapter(cfg=GlintConfig.research(), device="cpu")
    state = adapter.new_state()
    for t, continuity in enumerate(("seek", "continuous")):
        frame = {
            name: (
                {"name": name, "dtype": "f16", "shape": [1, *array.shape[1:]]},
                gpb2.pack_array("f16", array[t : t + 1]),
            )
            for name, array in arrays.items()
        }
        adapter.step(state, _stream_c(continuity), continuity, (w, h), frame)
    assert told[0] is None and torch.equal(told[1], then["disocclusion"])
    assert len(warps) == 1 and torch.equal(warps[0][0], then["motion_bwd"])


@pytest.mark.parametrize("least", [2.2250738585072014e-308, 0.5])
def test_only_what_was_filmed_is_kept_at_the_least_precision_gauge_can_ask(least: float) -> None:
    """Gauge's `EVERY_OBSERVED_PIXEL` is the least f64 above 0, which an f32 rounds to 0."""
    w, h = 16, 8
    drawn = np.full((1, h, w, 3), 0.2, dtype=np.float16)
    footage = np.full((1, h, w, 3), 0.9, dtype=np.float16)
    precision = np.zeros((1, h, w, 1), dtype=np.float32)
    precision[:, :, : w // 2] = 1.0
    tensors = {
        name: (
            {"name": name, "dtype": dtype, "shape": list(array.shape)},
            gpb2.pack_array(dtype, array),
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
    assert np.abs(rgb[:, :, w // 2 + 2 :].astype(np.float32) - 0.2).max() < 0.1


@pytest.mark.parametrize("mode", ["forward", "relight", "harmonize", "complete"])
def test_nothing_is_made_where_the_engine_drew_nothing(mode: str) -> None:
    """A sky with no surface, light or footage comes back as it was sent, whatever the net says."""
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
        name: ({"name": name, "dtype": dtype, "shape": list(data.shape)}, gpb2.pack_array(dtype, data))
        for name, (dtype, data) in sent.items()
    }
    outputs, _, _ = adapter.step(adapter.new_state(), stream_c, "seek", (side, side), tensors)
    made = np.frombuffer(outputs[0]["data"], np.float16).reshape(side, side, 3)
    nothing = np.ones((side, side), bool)
    nothing[ground] = nothing[smoke] = nothing[film] = False
    assert made[ground].any() and not np.array_equal(made[ground], direct[0, ground])
    assert not np.array_equal(made[smoke], volume[0][smoke])
    assert made[nothing].any() == (mode == "complete")
