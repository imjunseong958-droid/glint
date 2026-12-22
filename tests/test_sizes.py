"""The research model, the scaled one, and what a size is worth (`glint.spec`, `glint.study`)."""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from glint import kpb2
from glint.flow import GlintFlowMatcher
from glint.serve import cli_main
from glint.spec import GLINT_COND_PHYS_CHANNELS, GlintConfig
from glint.study import gain_per_doubling, gmacs_full_hd


def test_sizes_differ_in_width_and_depth_alone() -> None:
    """What is found out on the research model is true of the scaled one only if nothing else is."""
    small, large = GlintConfig.research(), GlintConfig.scaled()
    differs = {f.name for f in fields(GlintConfig) if getattr(small, f.name) != getattr(large, f.name)}
    assert differs <= {"base_dim", "depth", "mem_dim", "time_dim", "ref_dim"}
    grown = large.base_dim / small.base_dim
    for name in ("mem_dim", "time_dim", "ref_dim"):
        assert getattr(large, name) == grown * getattr(small, name)
    assert GlintConfig.preset("48x2") == GlintConfig.sized(48, 2)
    assert GlintConfig.preset("research") == small and GlintConfig.preset("scaled") == large
    for wrong in ("nano", "pro", "20x1", "48x0", "48"):
        with pytest.raises(ValueError):
            GlintConfig.preset(wrong)


def test_a_deeper_net_has_the_shallow_one_in_it_and_every_block_is_used() -> None:
    torch.manual_seed(0)
    shallow, deep = (GlintFlowMatcher(GlintConfig.sized(8, depth)).net for depth in (1, 3))
    assert set(shallow.state_dict()) < set(deep.state_dict())
    torch.nn.init.normal_(deep.out_proj.weight, std=0.01)
    made, _ = deep(
        torch.randn(1, 3, 32, 32),
        torch.full((1,), 0.5),
        torch.randn(1, GLINT_COND_PHYS_CHANNELS, 32, 32),
        torch.zeros(1, dtype=torch.long),
    )
    made.square().sum().backward()
    added = {name: p for name, p in deep.named_parameters() if name.startswith("deeper.")}
    assert len({name.split(".")[1] for name in added}) == 7
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in added.values())
    # Twice the width is four times the work, but for what the input and output layers add.
    works = [gmacs_full_hd(GlintConfig.sized(width)) for width in (24, 48)]
    assert 3.0 < works[1] / works[0] < 4.0


def _scene(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    w, h = 32, 32
    drawn = rng.uniform(0.2, 0.8, (1, h, w, 3)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    policy = {"mode": "forward"}
    clock = {"time_flicks": 0, "continuity": "seek"}
    path.write_bytes(
        kpb2.encode(
            "file",
            {"frames": 1, "size": [w, h], "stream_c": [{"policy": policy, "clock": clock}]},
            [
                {"name": name, "dtype": "f16", "shape": [1, h, w, 3], "data": data}
                for name, data in (
                    ("direct_radiance", drawn),
                    ("target_rgb", (drawn * 1.1).astype(np.float16)),
                )
            ],
        )
    )


def test_a_study_trains_and_scores_each_size_on_files_it_was_not_trained_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in range(4):
        _scene(tmp_path / "train" / f"{seed}.kpb2", seed)
    for name in ("rooms", "open"):
        _scene(tmp_path / name / "held.kpb2", len(name) + 100)
    asked = ["study", "--sizes", "16x1,8x1", "--seeds", "1", "--stage1", "2", "--batch-size", "2"]
    asked += ["--kpb2-dir", str(tmp_path / "train"), "--out", str(tmp_path / "study.json")]
    held = [word for name in ("rooms", "open") for word in ("--held-dir", str(tmp_path / name))]
    assert cli_main(asked + held) == 0
    said = json.loads((tmp_path / "study.json").read_text())
    small, large = said["sizes"]
    assert (small["size"], large["size"]) == ("8x1", "16x1") and small["params"] < large["params"]
    for name in ("rooms", "open"):
        # Its picture is 1 of the 1.1 of the target.
        assert small["engine_pct"][name] == pytest.approx(100 * 0.1 / 1.1, abs=0.05)
        told = gain_per_doubling(
            (small["params"], small["model_pct"][name]), (large["params"], large["model_pct"][name])
        )
        assert large["gain_per_doubling_pct"][name] == pytest.approx(told, abs=0.06)
    assert len(said["runs"]) == 2 and len(capsys.readouterr().out.splitlines()) >= 4

    with pytest.raises(ValueError, match="trained on"):
        cli_main(asked + ["--held-dir", str(tmp_path / "train")])
    assert gain_per_doubling((100, 4.0), (400, 1.0)) == pytest.approx(50.0)
