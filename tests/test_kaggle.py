"""End-to-end tests for the unified GLINT Kaggle console CLI and bootstrapper."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from glint import gpb2
from glint.cli import cli_main
from glint.gmdl import load_glint_from_gmdl
from glint.kaggle import prepare_kaggle_data, run_kaggle, scene_key
from glint.spec import GlintConfig

REPO = Path(__file__).resolve().parents[1]


def _gauge_file(path: Path, seed: int, *, off: float = 1.1, targets: bool = True) -> None:
    frames, side = 2, 32
    drawn = np.random.default_rng(seed).uniform(0.2, 0.8, (frames, side, side, 3)).astype(np.float16)
    made = {"direct_radiance": drawn, "motion_bwd": np.zeros((frames, side, side, 2), np.float16)}
    if targets:
        made["target_rgb"] = (drawn * off).astype(np.float16)
    said = [
        {"policy": {"mode": "forward"}, "clock": {"time_flicks": at, "continuity": "continuous" if at else "cut"}}
        for at in range(frames)
    ]
    tensors = [
        {"name": name, "dtype": gpb2.SPEC[name]["dtype"], "shape": list(data.shape), "data": data}
        for name, data in made.items()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gpb2.encode("file", {"frames": frames, "size": [side, side], "stream_c": said}, tensors))


def _load_bootstrap_module():
    spec = importlib.util.spec_from_file_location("glint_kaggle_run", REPO / "kaggle_run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_cli_trains_checks_and_benches_research_model(tmp_path: Path) -> None:
    data = tmp_path / "input" / "gauge"
    for seed in range(4):
        _gauge_file(data / "gauge_gpb2" / f"room{seed:06d}-project-s1-000000.gpb2", seed)
    for seed in range(2):
        _gauge_file(data / "held" / f"room{seed:06d}-project-s1-000000.gpb2", 100 + seed)
        _gauge_file(data / "1_path_a_pixel" / f"room{seed:06d}-project-s1-000000.gpb2", 100 + seed, off=1.5)

    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "kaggle",
            "--preset",
            "smoke",
            "--input-dir",
            str(tmp_path / "input"),
            "--work-dir",
            str(tmp_path / "work"),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0

    cfg, _, manifest = load_glint_from_gmdl(out_dir / "glint_research.gmdl")
    assert replace(cfg, trust=(1.0, 1.0)) == GlintConfig.research() and manifest["family"] == "glint"

    said = json.loads((out_dir / "bench" / "bench.json").read_text(encoding="utf-8"))
    assert [size["model"] for size in said["sizes"]] == ["Research"]
    assert [point["step"] for point in said["curves"]["Research"]] == [0, 4, 8]
    assert {row["method"] for row in said["quality"]} >= {"Engine", "Research", "1 path a pixel"}
    assert all(row["scenes"] == 2 for row in said["quality"])
    assert {row["footage"] for row in said["speed"] if row["model"] == "Research"} == {False, True}

    summary = json.loads((out_dir / "kaggle_summary.json").read_text(encoding="utf-8"))
    assert summary["repo"] == "glint"
    assert summary["preset"] == "smoke"
    assert summary["results"]["check"]["observed_pixels_unchanged"] is True
    assert Path(summary["artifacts"]["gmdl"]).is_file()
    assert Path(summary["artifacts"]["bench_html"]).is_file()


def test_a_scene_held_out_is_wholly_held_out(tmp_path: Path) -> None:
    for room in range(10):
        for first in (0, 8, 16):
            _gauge_file(tmp_path / "input" / f"room{room:06d}-project-s1-{first:06d}.gpb2", room)
    prep = prepare_kaggle_data(tmp_path / "input", tmp_path / "work", auto_fetch=False)
    trained = {scene_key(file) for file in prep.train_files}
    held = {scene_key(file) for file in prep.held_files}
    assert len(held) == 2 and len(trained) == 8 and not (trained & held)
    assert prep.held_dir is not None and prep.train_dir is not None
    assert len(prep.held_files) == 6 == len(list(prep.held_dir.rglob("*.gpb2")))
    assert len(list(prep.train_dir.rglob("*.gpb2"))) == 24


def test_files_without_targets_are_refused(tmp_path: Path) -> None:
    _gauge_file(tmp_path / "input" / "packed" / "shot.gpb2", 0, targets=False)
    with pytest.raises(ValueError, match="packed has no targets"):
        prepare_kaggle_data(tmp_path / "input", tmp_path / "work", auto_fetch=False)


def test_kaggle_dry_run_and_bootstrap_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = run_kaggle(
        preset="smoke",
        input_dir=tmp_path / "empty_input",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        auto_fetch=False,
        device="cpu",
        dry_run=True,
    )
    assert summary["repo"] == "glint"
    assert summary["dry_run"] is True
    assert not (tmp_path / "out" / "glint_research.gmdl").exists()

    boot = _load_bootstrap_module()
    assert boot.REPO_NAME == "glint"
    assert boot.RUNNER_MODULE == "glint.kaggle"
    monkeypatch.setattr(sys, "argv", ["ipykernel_launcher.py", "-f", "/tmp/kernel.json"])
    assert boot._default_argv(None) == []
    assert boot.main(["--bootstrap-help"]) == 0
    assert not list((REPO / "notebooks").glob("*.ipynb"))
