"""What `glint bench` measures and draws (`glint.metrics`, `glint.bench`, `glint.report`)."""

from __future__ import annotations

from html import unescape
import json
from pathlib import Path
import re
import time

import numpy as np
import pytest
import torch

from glint import bench, kpb2, metrics
from glint.serve import cli_main


def _light() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:40, :64]
    target = np.stack([np.exp(np.sin(x / 9) + np.cos(y / 7 + c)) for c in range(3)], -1).astype(np.float32)
    off = 1.0 + 0.1 * np.sin(1.7 * x + 2.3 * y)[..., None].astype(np.float32)
    return target, target * off


def test_measures_are_the_ones_papers_report() -> None:
    """PSNR and SSIM against what scikit-image 0.26 says of the same two pictures."""
    target, made = _light()
    scale = metrics.exposure(target)
    on, screen = metrics.shown(target * scale), metrics.shown(made * scale)
    assert metrics.psnr(on, screen) == pytest.approx(35.69695, abs=1e-3)
    assert metrics.ssim(on, screen) == pytest.approx(0.940581, abs=1e-5)
    same, off = metrics.compare(target, target, scale), metrics.compare(target, made, scale)
    assert same["psnr"] == 100.0 and same["ssim"] == pytest.approx(1.0)
    for name, metric in metrics.METRICS.items():
        if name == "tpsnr":
            continue
        assert (off[name] < same[name]) if metric["up"] else (off[name] > same[name] == 0.0)
    # The same scene under twice the light is as well made.
    assert metrics.compare(2 * target, 2 * made, metrics.exposure(2 * target)) == pytest.approx(off, rel=1e-3)


def test_flicker_is_told_from_what_is_wrong_in_every_frame_alike() -> None:
    target, made = _light()
    steady = metrics.compare_sequence([target] * 3, [made] * 3)
    flickers = metrics.compare_sequence([target] * 3, [made, target, made])
    assert steady["tpsnr"] == 100.0 > flickers["tpsnr"]
    assert flickers["psnr"] > steady["psnr"]
    assert "tpsnr" not in metrics.compare_sequence([target], [made])


def test_a_gpu_is_read_as_nvidia_smi_tells_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "nvidia-smi"
    fake.write_text(
        "#!/bin/sh\necho '60.0, 90, 1500, 70'\necho '[N/A], 90, 1500, 70'\necho '70.0, 100, 1590, 74'\nexec sleep 30\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr(bench, "_gpu_id", lambda _device: "0")
    with bench.watched(torch.device("cuda")) as gpu:
        assert gpu == {}
        time.sleep(0.3)
    assert gpu == {"watts": 65.0, "busy_pct": 95.0, "clock_mhz": 1545, "celsius": 74}
    with bench.watched(torch.device("cpu")) as nothing:
        pass
    assert nothing == {}


def _scene(path: Path, seed: int, *, frames: int = 2, off: float = 1.1) -> None:
    rng = np.random.default_rng(seed)
    w, h = 32, 32
    drawn = rng.uniform(0.2, 0.8, (frames, h, w, 3)).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    said = [
        {"policy": {"mode": "forward"}, "clock": {"time_flicks": at, "continuity": "continuous" if at else "cut"}}
        for at in range(frames)
    ]
    tensors = [
        {"name": name, "dtype": "f16", "shape": [frames, h, w, 3], "data": data}
        for name, data in (("direct_radiance", drawn), ("target_rgb", (drawn * off).astype(np.float16)))
    ]
    path.write_bytes(kpb2.encode("file", {"frames": frames, "size": [w, h], "stream_c": said}, tensors))


def test_a_training_and_its_bench_are_drawn_as_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in range(6):
        _scene(tmp_path / "train" / f"{seed}.kpb2", seed)
    for seed in range(3):
        _scene(tmp_path / "held" / f"{seed}.kpb2", 100 + seed)
        _scene(tmp_path / "one_path" / f"{seed}.kpb2", 100 + seed, off=1.5)
    kmdl = tmp_path / "glint_small.kmdl"
    train = ["train", "--preset", "8x1", "--kpb2-dir", str(tmp_path / "train"), "--stage1", "4", "--stage2", "0"]
    train += ["--stage3", "0", "--batch-size", "2", "--val-every", "2", "--out", str(kmdl)]
    assert cli_main(train) == 0
    curve = bench.read_curve(tmp_path / "glint_small.curve.jsonl")
    assert [point["step"] for point in curve] == [0, 2, 4]
    for key in ("taught", "held"):  # Untrained, its picture is the engine's: 1 of the 1.1 of the target.
        assert curve[0][f"{key}_pct"] == curve[0][f"{key}_engine_pct"] == pytest.approx(100 * 0.1 / 1.1, abs=0.05)
        assert curve[-1][f"{key}_pct"] != curve[0][f"{key}_pct"]
    assert curve[0]["sec"] == 0.0 < curve[1]["sec"] < curve[2]["sec"]

    capsys.readouterr()
    asked = ["bench", "--kmdl", str(kmdl), "--held-dir", str(tmp_path / "held"), "--device", "cpu"]
    asked += ["--traced-dir", str(tmp_path / "one_path"), "--out", str(tmp_path / "bench")]
    assert cli_main([*asked, "--resolutions", "32x32", "--seconds", "0"]) == 0
    said = json.loads((tmp_path / "bench" / "bench.json").read_text())
    assert said["curves"] == {"Small": curve} and said["left_out"] == []
    quality = {row["method"]: row for row in said["quality"]}
    assert list(quality) == ["Engine", "Small", "Engine + OIDN", "one path", "one path + OIDN"]
    assert quality["Engine"]["err_pct"] == pytest.approx(100 * 0.1 / 1.1, abs=0.05)
    assert quality["one path"]["err_pct"] == pytest.approx(100 * 0.4 / 1.1, abs=0.2)
    assert all(set(metrics.METRICS) < set(row) for row in said["quality"])
    timed = {(row["model"], row["footage"]): row for row in said["speed"]}
    assert set(timed) == {("Small", False), ("Small", True), ("OIDN", False)}
    for row in timed.values():
        assert 0.0 < row["p50_ms"] <= row["p90_ms"] <= row["p99_ms"] and row["frames"] >= bench.LEAST_FRAMES
    for footage in (False, True):
        stages = timed["Small", footage]["stages_ms"]
        assert list(stages) == list(bench.STAGES) and min(stages.values()) >= 0.0 < stages["net"]

    page = (tmp_path / "bench" / "report.html").read_text()
    taught, held, speed = (json.loads(unescape(one)) for one in re.findall(r'data-lines="([^"]*)"', page))
    assert taught["rows"][0]["name"].startswith("Small, ") and held["rows"][1]["name"] == "Engine"
    assert held["rows"][0]["said"] == [f"{point['held_pct']:.2f}%" for point in curve]
    assert [row["name"] for row in speed["rows"]] == ["Small", "OIDN", "60 fps", "24 fps"]
    # The target, and five ways to make it, each with where it is wrong; and nothing loaded from elsewhere.
    assert page.count('src="data:image/png;base64,') == 11 and "http" not in page

    (tmp_path / "one_path" / "2.kpb2").unlink()
    with pytest.raises(ValueError, match="one path.*2.kpb2"):
        cli_main([*asked, "--resolutions", ""])
