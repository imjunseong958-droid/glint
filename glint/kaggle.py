"""Unified Kaggle console runner for GLINT (`glint kaggle` / `python -m glint.kaggle`).

Replaces `notebooks/glint_research.ipynb` with a direct console CLI implementing the
shared `glint` / `geode` / `bloch` Kaggle spec:
  1. Sort and validate attached Gauge `.gpb2` inputs (`train`, `held`, `1_path_a_pixel`)
     or auto-fetch CC0 HDRIs/PBR textures when no `.gpb2` dataset is attached.
  2. Train on every available GPU (auto `torch.distributed.run` NCCL DDP on 2x T4).
  3. Verify the exported `.gmdl` capsule in-process (observed-pixel lock, `.gpb2`
     round-trip, NFE={1,2,4} error table, and projector benchmarks).
  4. Run `glint bench` (`bench/report.html` + `bench/bench.json`) and emit
     `kaggle_summary.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

FEW_PATHS_DIR = "1_path_a_pixel"
DEFAULT_FETCH_COUNTS = "polyhaven_hdris=48,ambientcg_hdris=16,polyhaven_textures=32"

PRESETS: dict[str, dict[str, Any]] = {
    "kaggle": {
        "steps": (800, 200, 200),
        "batch_size": 32,
        "size": 128,
        "model_size": "research",
        "lr": 2e-3,
        "score_every": 80,
        "bench_at": "720p,1080p,1440p,4K",
        "bench_seconds": 2.0,
    },
    "kaggle-fast": {
        "steps": (200, 60, 60),
        "batch_size": 32,
        "size": 128,
        "model_size": "research",
        "lr": 2e-3,
        "score_every": 40,
        "bench_at": "720p,1080p",
        "bench_seconds": 1.0,
    },
    "smoke": {
        "steps": (4, 2, 2),
        "batch_size": 2,
        "size": 32,
        "model_size": "research",
        "lr": 2e-3,
        "score_every": 4,
        "bench_at": "32x32",
        "bench_seconds": 0.0,
    },
}


@dataclass(frozen=True)
class PreparedData:
    train_dir: Path | None
    held_dir: Path | None
    few_dir: Path | None
    pictures_dir: Path | None
    train_files: list[Path]
    held_files: list[Path]
    few_files: list[Path]
    warnings: list[str]


def is_kaggle() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def default_out_dir() -> Path:
    return Path("/kaggle/working/glint") if is_kaggle() else Path("outputs/glint")


def default_input_dir() -> Path | None:
    kaggle_in = Path("/kaggle/input")
    return kaggle_in if kaggle_in.exists() else None


def parse_steps(spec: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--steps must be 3 comma-separated ints (stage1,stage2,stage3), got {spec!r}")
    vals = tuple(int(p) for p in parts)
    if any(v < 0 for v in vals):
        raise ValueError(f"--steps values must be non-negative, got {vals}")
    return vals  # type: ignore[return-value]


def scene_key(file: Path) -> tuple[Path, str]:
    """Gauge names files `<project>-<sequence>-<first_frame>`: a sequence is one scene."""
    return file.parent, file.stem.rsplit("-", 1)[0]


def _gather_symlinks(work_dir: Path, input_root: Path, name: str, files: list[Path]) -> Path | None:
    target = work_dir / name
    shutil.rmtree(target, ignore_errors=True)
    for file in files:
        link = target / file.relative_to(input_root)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(file.resolve())
    return target if files else None


def _run_stream(
    command: list[str] | tuple[str, ...],
    *,
    told: Callable[[str], None] = print,
    env: dict[str, str] | None = None,
) -> None:
    with subprocess.Popen(
        [str(part) for part in command],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as program:
        assert program.stdout is not None
        for line in program.stdout:
            told(line.rstrip())
    if program.returncode:
        raise RuntimeError(f"{command[0]} failed with {program.returncode}: see above")


def _in_ipython_notebook() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return ip is not None and ip.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def prepare_kaggle_data(
    input_dir: Path | None,
    work_dir: Path,
    *,
    pictures_first: bool = False,
    auto_fetch: bool = True,
    fetch_counts: str = DEFAULT_FETCH_COUNTS,
    dry_run: bool = False,
) -> PreparedData:
    """Sort Gauge `.gpb2` inputs into train/held/few-path sets and prepare optional picture pretraining."""
    from glint import gpb2
    from glint.data import discover_image_files
    from glint.train import held_back

    warnings: list[str] = []
    gauge: list[Path] = sorted(input_dir.rglob("*.gpb2")) if (input_dir and input_dir.exists()) else []
    few = [file for file in gauge if FEW_PATHS_DIR in file.relative_to(input_dir).parts] if input_dir else []
    held = (
        [file for file in gauge if "held" in file.relative_to(input_dir).parts and file not in few]
        if input_dir
        else []
    )
    train = [file for file in gauge if file not in few and file not in held]

    if train and not held:
        scenes = sorted({scene_key(file) for file in train})
        out = set(random.Random(0).sample(scenes, held_back(len(scenes))))
        held = [file for file in train if scene_key(file) in out]
        train = [file for file in train if scene_key(file) not in out]

    if few and not ({file.name for file in held} <= {file.name for file in few}):
        msg = f"Left out {FEW_PATHS_DIR}: it has not every file of what is held out"
        print(msg, flush=True)
        warnings.append(msg)
        few = []

    for file in {file.parent: file for file in gauge}.values():
        has = {entry["name"] for entry in gpb2.parse(file.read_bytes(), expected_kind="file").entries}
        if "target_rgb" not in has:
            raise ValueError(f"{file.parent} has no targets: make it with `gauge posterior dataset --target`")
        for name in ("motion_bwd", "albedo", "pbr"):
            if name not in has:
                msg = f"WARNING: {file.parent} has no {name}, which a newer Gauge sends the model: make it again"
                print(msg, flush=True)
                warnings.append(msg)

    if input_dir is not None and not dry_run:
        train_dir = _gather_symlinks(work_dir, input_dir, "train", train)
        held_dir = _gather_symlinks(work_dir, input_dir, "held", held)
        few_dir = _gather_symlinks(work_dir, input_dir, FEW_PATHS_DIR, few)
    else:
        train_dir = (work_dir / "train") if train else None
        held_dir = (work_dir / "held") if held else None
        few_dir = (work_dir / FEW_PATHS_DIR) if few else None

    print(f"Gauge files: {len(train)} to train on, {len(held)} held out, {len(few)} of few paths", flush=True)

    pictures_dir: Path | None = None
    if pictures_first or not train:
        has_attached_imgs = bool(
            input_dir and input_dir.exists() and any(discover_image_files([input_dir], filter_decodable=True))
        )
        if has_attached_imgs:
            pictures_dir = input_dir
        elif auto_fetch:
            pictures_dir = work_dir / "pictures"
            if not dry_run:
                _run_stream(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "glint.cli",
                        "fetch-data",
                        "--out-dir",
                        str(pictures_dir),
                        "--counts",
                        fetch_counts,
                    ]
                )
    if not train:
        msg = "WARNING: nothing of Gauge's to train on, so the net learns texture and no light"
        print(msg, flush=True)
        warnings.append(msg)

    return PreparedData(
        train_dir=train_dir,
        held_dir=held_dir,
        few_dir=few_dir,
        pictures_dir=pictures_dir,
        train_files=train,
        held_files=held,
        few_files=few,
        warnings=warnings,
    )


def _model_filename(model_size: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in model_size.strip())
    return f"glint_{safe or 'research'}.gmdl"


def _resolve_device(device_arg: str) -> tuple[str, int, list[str]]:
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    if device_arg == "auto":
        return ("cuda" if gpu_count > 0 else "cpu"), gpu_count, gpu_names
    return device_arg, (gpu_count if device_arg == "cuda" else 0), gpu_names


def _train_stage(
    data_flags: list[str],
    model_path: Path,
    *,
    model_size: str,
    steps: tuple[int, int, int],
    batch_size: int,
    size: int,
    lr: float,
    seed: int,
    score_every: int,
    device: str,
    gpus: int,
    use_ddp: bool,
    start_from: str = "",
) -> dict[str, Any]:
    from glint.bench import read_curve
    from glint.report import curves

    curve_path = model_path.with_suffix(".curve.jsonl")
    curve_path.unlink(missing_ok=True)
    chart = None
    drawn: list[dict[str, Any]] = []
    if _in_ipython_notebook():
        from IPython.display import HTML, display

        chart = display(HTML(""), display_id=True)

    def _told(line: str) -> None:
        nonlocal drawn
        print(line, flush=True)
        if chart is not None:
            points = read_curve(curve_path)
            if points != drawn:
                drawn = points
                from IPython.display import HTML

                chart.update(HTML(curves({model_size.title(): points})))

    asked: list[str] = [
        "--preset",
        model_size,
        *data_flags,
        "--batch-size",
        str(batch_size),
        "--lr",
        str(lr),
        "--seed",
        str(seed),
        "--stage1",
        str(steps[0]),
        "--stage2",
        str(steps[1]),
        "--stage3",
        str(steps[2]),
        "--warmup-steps",
        str(sum(steps) // 20),
        "--height",
        str(size),
        "--width",
        str(size),
        "--prefetch-batches",
        "3",
        "--log-every",
        str(score_every),
        "--val-every",
        str(score_every),
        "--device",
        device,
        "--out",
        str(model_path),
        "--out-pt",
        str(model_path.with_suffix(".pt")),
        "--report-json",
        str(model_path.with_suffix(".json")),
    ]
    if start_from:
        asked += ["--init-checkpoint", start_from]
    if device == "cuda":
        asked += ["--compile"]

    if use_ddp and device == "cuda" and gpus > 1:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={gpus}",
            "-m",
            "glint.cli",
            "train",
            "--ddp",
            *asked,
        ]
        env = {**os.environ, "NCCL_IB_DISABLE": os.environ.get("NCCL_IB_DISABLE", "1")}
        _run_stream(cmd, told=_told, env=env)
    else:
        cmd = [sys.executable, "-u", "-m", "glint.cli", "train", *asked]
        _run_stream(cmd, told=_told)

    if chart is not None:
        _told("")

    report = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    scored = report["val"]
    print(
        f"{model_path.name}: {report['wall_sec'] / 60:.1f} min, {report['perf']['samples_per_sec']:.0f} frames/s; "
        f"off by {scored['val_model_err_pct']:.2f}% on what it held back, "
        f"the engine by {scored['val_engine_err_pct']:.2f}%",
        flush=True,
    )
    return report


def _verify_gmdl(model_path: Path, held_files: list[Path], *, device: str) -> dict[str, Any]:
    import numpy as np
    import torch

    from glint import gpb2
    from glint.bench import live_frames
    from glint.benchmarks import run_all_benchmarks
    from glint.data import Gpb2SequenceDataset
    from glint.infer import GlintPosteriorAdapter
    from glint.train import evaluate_matcher

    adapter = GlintPosteriorAdapter(gmdl_path=model_path, device=device)
    assert adapter.capabilities["extra"]["checkpoint_loaded"]
    size_mb = model_path.stat().st_size / (1024**2)
    params = adapter.matcher.net.num_parameters()
    print(f"{model_path.name}: {size_mb:.2f} MB, {params:,} parameters", flush=True)

    policy = {"mode": "forward", "preserve_observed_min_precision": 5.0, "y_obs_already_filtered": True}
    state = adapter.new_state()
    for at, frame in enumerate(live_frames((64, 64))):
        _, off, _ = adapter.step(state, {"policy": policy}, "continuous" if at else "cut", (64, 64), frame)
        assert off == 0.0, f"observed pixels came back changed, by {off}"
    print("Observed pixels come back unchanged", flush=True)

    nfe_table: dict[str, dict[str, float]] = {}
    verified_file: str | None = None
    if held_files:
        sent = held_files[0].read_bytes()
        made = gpb2.parse(adapter.run_gpb2_file(sent), expected_kind="file")
        made.verify_hashes()
        asked = gpb2.parse(sent, expected_kind="file").manifest
        assert (made.manifest["frames"], made.manifest["size"]) == (asked["frames"], asked["size"])
        assert np.isfinite(made.array("hdr_linear_rgb")).all()
        verified_file = held_files[0].name
        print(f"Verified {verified_file} in-process: {asked['frames']} frames of {asked['size']}", flush=True)

        scenes = Gpb2SequenceDataset(held_files)
        print(f"\n{'Evaluations':>11}  {'Off':>6}  {'Engine':>6}", flush=True)
        for nfe in (1, 2, 4):
            each = [
                evaluate_matcher(adapter.matcher, [scenes[at]], adapter.device, nfe_steps=nfe)
                for at in range(len(held_files))
            ]
            off_pct = float(np.mean([one["val_model_err_pct"] for one in each]))
            eng_pct = float(np.mean([one["val_engine_err_pct"] for one in each]))
            nfe_table[str(nfe)] = {"model_err_pct": round(off_pct, 4), "engine_err_pct": round(eng_pct, 4)}
            print(f"{nfe:11d}  {off_pct:5.2f}%  {eng_pct:5.2f}%", flush=True)

    proj_bench = {name: said for name, said in run_all_benchmarks().items() if name != "lineup"}
    print("\nThe projector by itself:", flush=True)
    print(json.dumps(proj_bench, indent=2), flush=True)

    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "gmdl_mb": round(size_mb, 4),
        "params": int(params),
        "observed_pixels_unchanged": True,
        "verified_gpb2": verified_file,
        "nfe_eval": nfe_table,
        "projector_benchmarks": proj_bench,
    }


def _run_bench(
    model_path: Path,
    *,
    compare_with: list[Path],
    held_dir: Path | None,
    few_dir: Path | None,
    bench_at: str,
    bench_seconds: float,
    device: str,
    out_dir: Path,
) -> Path:
    bench_out = out_dir / "bench"
    asked = [
        "--device",
        device,
        "--resolutions",
        bench_at,
        "--seconds",
        str(bench_seconds),
        "--out",
        str(bench_out),
    ]
    for model in (model_path, *compare_with):
        asked += ["--gmdl", str(model)]
    if held_dir is not None:
        asked += ["--held-dir", str(held_dir)]
    if held_dir is not None and few_dir is not None:
        asked += ["--traced-dir", str(few_dir)]
    _run_stream([sys.executable, "-u", "-m", "glint.cli", "bench", *asked])

    report_html = bench_out / "report.html"
    if _in_ipython_notebook() and report_html.is_file():
        from html import escape
        from IPython.display import HTML, display

        html = report_html.read_text(encoding="utf-8")
        display(HTML(f'<iframe srcdoc="{escape(html)}" style="width:100%;height:1000px;border:0"></iframe>'))
    return bench_out


def run_kaggle(
    *,
    preset: str = "kaggle",
    input_dir: Path | None = None,
    out_dir: Path | None = None,
    work_dir: Path = Path("/tmp/glint_work"),
    model_size: str | None = None,
    steps: tuple[int, int, int] | None = None,
    batch_size: int | None = None,
    size: int | None = None,
    lr: float | None = None,
    score_every: int | None = None,
    start_from: str = "",
    pictures_first: bool = False,
    auto_fetch: bool = True,
    fetch_counts: str = DEFAULT_FETCH_COUNTS,
    compare_with: list[Path] | None = None,
    bench_at: str | None = None,
    bench_seconds: float | None = None,
    device: str = "auto",
    no_ddp: bool = False,
    seed: int = 42,
    skip_tests: bool = False,
    skip_bench: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the end-to-end GLINT Kaggle console pipeline and return the summary dict."""
    t0 = time.perf_counter()
    cfg = dict(PRESETS[preset])
    resolved_steps = steps if steps is not None else tuple(cfg["steps"])
    resolved_batch = int(batch_size if batch_size is not None else cfg["batch_size"])
    resolved_size = int(size if size is not None else cfg["size"])
    resolved_model_size = str(model_size if model_size is not None else cfg["model_size"])
    resolved_lr = float(lr if lr is not None else cfg["lr"])
    resolved_score_every = int(score_every if score_every is not None else cfg["score_every"])
    resolved_bench_at = str(bench_at if bench_at is not None else cfg["bench_at"])
    resolved_bench_seconds = float(bench_seconds if bench_seconds is not None else cfg["bench_seconds"])
    resolved_out = (out_dir if out_dir is not None else default_out_dir()).resolve()
    resolved_input = input_dir.resolve() if input_dir is not None else default_input_dir()
    resolved_work = work_dir.resolve()
    resolved_compare = [p.resolve() for p in (compare_with or [])]

    resolved_device, gpus, gpu_names = _resolve_device(device)
    use_ddp = (not no_ddp) and resolved_device == "cuda" and gpus > 1

    print(
        f"[glint:kaggle:{preset}] device={resolved_device} gpus={gpus} ({', '.join(gpu_names) or 'CPU'}) "
        f"ddp={use_ddp} model={resolved_model_size} steps={resolved_steps} batch={resolved_batch} size={resolved_size}",
        flush=True,
    )

    prepared = prepare_kaggle_data(
        resolved_input,
        resolved_work,
        pictures_first=pictures_first,
        auto_fetch=auto_fetch,
        fetch_counts=fetch_counts,
        dry_run=dry_run,
    )
    model_path = resolved_out / _model_filename(resolved_model_size)

    summary: dict[str, Any] = {
        "repo": "glint",
        "preset": preset,
        "device": resolved_device,
        "gpus": gpus,
        "ddp": use_ddp,
        "out_dir": str(resolved_out),
        "dry_run": dry_run,
        "config": {
            "model_size": resolved_model_size,
            "steps": list(resolved_steps),
            "batch_size": resolved_batch,
            "size": resolved_size,
            "lr": resolved_lr,
            "score_every": resolved_score_every,
            "seed": seed,
            "pictures_first": pictures_first,
            "start_from": start_from,
            "bench_at": resolved_bench_at,
            "bench_seconds": resolved_bench_seconds,
        },
        "data": {
            "input_dir": str(resolved_input) if resolved_input else None,
            "train_gpb2": len(prepared.train_files),
            "held_gpb2": len(prepared.held_files),
            "few_gpb2": len(prepared.few_files),
            "pictures_dir": str(prepared.pictures_dir) if prepared.pictures_dir else None,
            "warnings": prepared.warnings,
        },
        "artifacts": {},
        "results": {},
    }

    if dry_run:
        summary["wall_seconds"] = round(time.perf_counter() - t0, 3)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    resolved_out.mkdir(parents=True, exist_ok=True)

    start_ckpt = start_from
    stage_lr = resolved_lr / 4.0 if start_ckpt else resolved_lr
    train_reports: dict[str, Any] = {}

    if prepared.pictures_dir is not None:
        first_model = model_path if prepared.train_dir is None else (resolved_out / "glint_pictures.gmdl")
        train_reports["pictures"] = _train_stage(
            ["--image-dir", str(prepared.pictures_dir)],
            first_model,
            model_size=resolved_model_size,
            steps=resolved_steps,
            batch_size=resolved_batch,
            size=resolved_size,
            lr=stage_lr,
            seed=seed,
            score_every=resolved_score_every,
            device=resolved_device,
            gpus=gpus,
            use_ddp=use_ddp,
            start_from=start_ckpt,
        )
        start_ckpt = str(first_model.with_suffix(".pt"))

    if prepared.train_dir is not None:
        train_reports["gauge"] = _train_stage(
            ["--gpb2-dir", str(prepared.train_dir)],
            model_path,
            model_size=resolved_model_size,
            steps=resolved_steps,
            batch_size=resolved_batch,
            size=resolved_size,
            lr=stage_lr,
            seed=seed,
            score_every=resolved_score_every,
            device=resolved_device,
            gpus=gpus,
            use_ddp=use_ddp,
            start_from=start_ckpt,
        )
    elif prepared.pictures_dir is None:
        train_reports["synthetic"] = _train_stage(
            ["--rich-hdr"],
            model_path,
            model_size=resolved_model_size,
            steps=resolved_steps,
            batch_size=resolved_batch,
            size=resolved_size,
            lr=stage_lr,
            seed=seed,
            score_every=resolved_score_every,
            device=resolved_device,
            gpus=gpus,
            use_ddp=use_ddp,
            start_from=start_ckpt,
        )

    summary["results"]["train"] = train_reports
    summary["artifacts"]["gmdl"] = str(model_path)
    summary["artifacts"]["pt"] = str(model_path.with_suffix(".pt"))
    summary["artifacts"]["report_json"] = str(model_path.with_suffix(".json"))

    if not skip_tests:
        summary["results"]["check"] = _verify_gmdl(model_path, prepared.held_files, device=resolved_device)

    if not skip_bench:
        bench_dir = _run_bench(
            model_path,
            compare_with=resolved_compare,
            held_dir=prepared.held_dir,
            few_dir=prepared.few_dir,
            bench_at=resolved_bench_at,
            bench_seconds=resolved_bench_seconds,
            device=resolved_device,
            out_dir=resolved_out,
        )
        summary["artifacts"]["bench_json"] = str(bench_dir / "bench.json")
        summary["artifacts"]["bench_html"] = str(bench_dir / "report.html")

    summary["wall_seconds"] = round(time.perf_counter() - t0, 3)
    summary_path = resolved_out / "kaggle_summary.json"
    summary["artifacts"]["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[glint:kaggle:{preset}] done in {summary['wall_seconds']:.1f}s -> {summary_path}", flush=True)
    return summary


def add_kaggle_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="kaggle", help="Run preset")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: /kaggle/working/glint on Kaggle else outputs/glint)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Input dataset root containing Gauge .gpb2 folders (default: /kaggle/input when present)",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/glint_work"), help="Scratch symlink/fetch directory")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-size", default=None, help="Preset or <width>x<depth> (default: research)")
    parser.add_argument("--steps", default=None, help="Override curriculum steps as S1,S2,S3 (e.g. 800,200,200)")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-GPU batch size")
    parser.add_argument("--size", type=int, default=None, help="Square training image resolution")
    parser.add_argument("--lr", type=float, default=None, help="Base learning rate")
    parser.add_argument("--score-every", type=int, default=None, help="Validation & curve logging interval")
    parser.add_argument("--start-from", default="", help="Checkpoint (.pt or .gmdl) to fine-tune from at LR/4")
    parser.add_argument("--pictures-first", action="store_true", help="Pretrain on pictures before Gauge .gpb2 files")
    parser.add_argument("--no-fetch", action="store_true", help="Disable CC0 Poly Haven/ambientCG API auto-fetch")
    parser.add_argument("--fetch-counts", default=DEFAULT_FETCH_COUNTS, help="Per-source counts for auto-fetched pictures")
    parser.add_argument(
        "--compare-with",
        action="append",
        type=Path,
        default=[],
        help="Earlier .gmdl files to bench beside the newly trained model (repeatable)",
    )
    parser.add_argument("--bench-at", default=None, help="Comma-separated bench resolutions (e.g. 720p,1080p,1440p,4K)")
    parser.add_argument("--bench-seconds", type=float, default=None, help="Minimum timing seconds per resolution")
    parser.add_argument("--no-ddp", action="store_true", help="Disable multi-GPU torchrun DDP")
    parser.add_argument("--skip-tests", action="store_true", help="Skip post-training .gmdl & projector verification")
    parser.add_argument("--skip-bench", action="store_true", help="Skip `glint bench` HTML/JSON benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print resolved plan without training")


def run_from_args(args: argparse.Namespace) -> int:
    steps = parse_steps(args.steps) if args.steps else None
    run_kaggle(
        preset=args.preset,
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        model_size=args.model_size,
        steps=steps,
        batch_size=args.batch_size,
        size=args.size,
        lr=args.lr,
        score_every=args.score_every,
        start_from=args.start_from,
        pictures_first=bool(args.pictures_first),
        auto_fetch=not bool(args.no_fetch),
        fetch_counts=args.fetch_counts,
        compare_with=list(args.compare_with or []),
        bench_at=args.bench_at,
        bench_seconds=args.bench_seconds,
        device=args.device,
        no_ddp=bool(args.no_ddp),
        seed=args.seed,
        skip_tests=bool(args.skip_tests),
        skip_bench=bool(args.skip_bench),
        dry_run=bool(args.dry_run),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glint kaggle",
        description="Unified GLINT Kaggle console runner (train + verify .gmdl + bench).",
    )
    add_kaggle_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
