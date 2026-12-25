"""The notebook, run from its first cell to its last on small files named as Gauge names them."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from glint import gpb2
from glint.gmdl import load_glint_from_gmdl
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


def _cells() -> dict[str, str]:
    notebooks = list((REPO / "notebooks").glob("*.ipynb"))
    assert [path.name for path in notebooks] == ["glint_research.ipynb"]
    cells = json.loads(notebooks[0].read_text(encoding="utf-8"))["cells"]
    assert not any(cell.get("outputs") for cell in cells)
    return {cell["id"]: "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"}


def _run(tmp_path: Path, *names: str) -> dict:
    cells, here = _cells(), {"__name__": "__main__"}
    exec(compile(cells["settings"], "settings", "exec"), here)
    here |= {"INPUT": tmp_path / "input", "OUT": tmp_path / "out", "WORK": tmp_path / "work", "REPO": REPO}
    here |= {"STEPS": (4, 2, 2), "BATCH": 2, "SCORE_EVERY": 4, "BENCH_AT": "32x32", "BENCH_SECONDS": 0.0}
    for name in names:
        exec(compile(cells[name], name, "exec"), here)
    return here


@pytest.fixture(autouse=True)
def _as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(os.getcwd())
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_the_notebook_trains_checks_and_benches_the_research_model(tmp_path: Path) -> None:
    pytest.importorskip("IPython")
    data = tmp_path / "input" / "gauge"
    for seed in range(4):
        _gauge_file(data / "gauge_gpb2" / f"room{seed:06d}-project-s1-000000.gpb2", seed)
    for seed in range(2):
        _gauge_file(data / "held" / f"room{seed:06d}-project-s1-000000.gpb2", 100 + seed)
        _gauge_file(data / "1_path_a_pixel" / f"room{seed:06d}-project-s1-000000.gpb2", 100 + seed, off=1.5)
    _run(tmp_path, "setup", "data", "train", "check", "bench")

    cfg, _, manifest = load_glint_from_gmdl(tmp_path / "out" / "glint_research.gmdl")
    # But for how far it is trusted, which is found on the held scenes.
    assert replace(cfg, trust=(1.0, 1.0)) == GlintConfig.research() and manifest["family"] == "glint"
    said = json.loads((tmp_path / "out" / "bench" / "bench.json").read_text())
    assert [size["model"] for size in said["sizes"]] == ["Research"]
    assert [point["step"] for point in said["curves"]["Research"]] == [0, 4, 8]
    assert {row["method"] for row in said["quality"]} >= {"Engine", "Research", "1 path a pixel"}
    assert all(row["scenes"] == 2 for row in said["quality"])
    assert {row["footage"] for row in said["speed"] if row["model"] == "Research"} == {False, True}


def test_a_scene_held_out_is_wholly_held_out(tmp_path: Path) -> None:
    for room in range(10):
        for first in (0, 8, 16):
            _gauge_file(tmp_path / "input" / f"room{room:06d}-project-s1-{first:06d}.gpb2", room)
    here = _run(tmp_path, "setup", "data")
    trained, held = ({here["scene"](file) for file in here[name]} for name in ("train", "held"))
    assert len(held) == 2 and len(trained) == 8 and not trained & held
    assert len(here["held"]) == 6 == len(list(here["HELD"].rglob("*.gpb2")))
    assert len(list(here["TRAIN"].rglob("*.gpb2"))) == 24


def test_files_without_targets_are_refused(tmp_path: Path) -> None:
    _gauge_file(tmp_path / "input" / "packed" / "shot.gpb2", 0, targets=False)
    with pytest.raises(ValueError, match="packed has no targets"):
        _run(tmp_path, "setup", "data")
