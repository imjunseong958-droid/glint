"""Offline training, benchmarking, data fetching, and `.gmdl` export CLI for GLINT.

Runtime inference in GAUGE runs natively in Rust/WGPU (`crates/compute/gauge-glint`)
directly from exported `.gmdl` v2 capsules — there is no HTTP server entrypoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from glint.flow import GlintFlowMatcher
from glint.gmdl import export_glint_to_gmdl
from glint.spec import GLINT_MODEL_VERSION, GlintConfig


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="glint", description=f"GLINT {GLINT_MODEL_VERSION} training & export CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sizes = "`research`, `scaled` or `<width>x<depth>`"

    tr = sub.add_parser("train", help="Run 3-stage GLINT curriculum training")
    tr.add_argument(
        "--preset", default=None, help=f"Its size: {sizes}; when absent, the checkpoint's, else `research`"
    )
    tr.add_argument("--stage1", type=int, default=50)
    tr.add_argument("--stage2", type=int, default=20)
    tr.add_argument("--stage3", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microsteps per optimizer step")
    tr.add_argument("--seq-frames", type=int, default=4, help="Frames per Stage-2 rollout sequence")
    tr.add_argument("--height", type=int, default=32)
    tr.add_argument("--width", type=int, default=32)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup optimizer steps")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--image-dir", action="append", default=None, help="HDR/EXR/PNG/JPG image folder or file (repeatable)")
    tr.add_argument("--gpb2-dir", action="append", default=None, help=".gpb2 bundle folder or file (repeatable)")
    tr.add_argument("--gpb2-mix", type=float, default=0.5, help="Fraction of batches drawn from .gpb2 when co-training with --image-dir")
    tr.add_argument("--hdr-weight", type=float, default=3.0, help="Relative sampling weight for true linear HDR over SDR")
    tr.add_argument("--init-checkpoint", default=None, help="Optional pretrained .gmdl or .pt checkpoint to fine-tune from")
    tr.add_argument("--rich-hdr", action="store_true", help="Use rich sunlit HDR procedural generator if no data attached")
    tr.add_argument("--compile", action="store_true", help="Enable torch.compile on U-Net + wavelet loss (CUDA)")
    tr.add_argument("--no-channels-last", action="store_true", help="Disable NHWC channels_last Tensor Core layout on CUDA")
    tr.add_argument("--no-gpu-data-synth", action="store_true", help="Disable batched GPU physics data synthesis")
    tr.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP autocast on CUDA")
    tr.add_argument("--prefetch-batches", type=int, default=2, help="Async CPU+CUDA stream prefetch depth")
    tr.add_argument("--image-cache-gb", type=float, default=4.0, help="In-RAM FP16 image cache size in GiB")
    tr.add_argument("--log-every", type=int, default=0, help="Print training telemetry every N optimizer steps")
    tr.add_argument("--val-every", type=int, default=0, help="Score the net every N optimizer steps, and write its errors beside --out as .curve.jsonl")
    tr.add_argument("--ddp", action="store_true", help="Enable multi-GPU NCCL DDP (launch via torchrun)")
    tr.add_argument("--out", default="glint_research.gmdl")
    tr.add_argument("--out-pt", default=None, help="Optional FP32 EMA PyTorch checkpoint output path (.pt)")
    tr.add_argument("--report-json", default=None, help="Optional JSON training report output path")
    tr.add_argument("--device", default="cpu")

    bm = sub.add_parser("benchmark", help="Run GLINT mathematical invariant & projector benchmarks")
    bm.add_argument("--size", type=int, default=64)

    be = sub.add_parser(
        "bench", help="Score trained models by the measures papers report, time them, and draw it as a page"
    )
    be.add_argument("--gmdl", action="append", required=True, help="A trained model (repeatable)")
    be.add_argument(
        "--held-dir", action="append", default=[], help=".gpb2 files to score on, called by the folder (repeatable)"
    )
    be.add_argument(
        "--traced-dir",
        action="append",
        default=[],
        help="The same scenes with targets of a few paths, to score beside the models, by the folder's name",
    )
    be.add_argument(
        "--resolutions", default="720p,1080p,1440p,4K", help="Comma-separated, also <W>x<H>; empty for no timing"
    )
    be.add_argument("--seconds", type=float, default=2.0, help="How long each is timed for at the least")
    be.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    be.add_argument("--out", default="./bench", help="The folder of report.html and bench.json")

    exp = sub.add_parser("export", help="Export a fresh preset .gmdl v2 capsule")
    exp.add_argument("--preset", default="research", help=f"Its size: {sizes}")
    exp.add_argument("--dtype", default="f16", choices=["f16", "f32"])
    exp.add_argument("--out", required=True)

    fd = sub.add_parser(
        "fetch-data",
        help="Download CC0 HDRIs and PBR albedo textures via keyless public APIs (Poly Haven, ambientCG, HF open-hdri-1k, Openverse)",
    )
    fd.add_argument("--out-dir", default="./open_hdr_data", help="Destination cache directory")
    fd.add_argument(
        "--sources",
        default="polyhaven_hdris,ambientcg_hdris,polyhaven_textures",
        help="Comma-separated sources: polyhaven_hdris,polyhaven_textures,ambientcg_hdris,ambientcg_materials,hf_open_hdri,openverse_cc0",
    )
    fd.add_argument(
        "--counts",
        default=None,
        help="Optional per-source limits as source=N,source2=M (e.g. polyhaven_hdris=48,ambientcg_hdris=16)",
    )
    fd.add_argument("--hdri-res", default="2k", choices=["1k", "2k", "4k"], help="Preferred HDRI resolution")
    fd.add_argument("--tex-res", default="1k", choices=["1k", "2k", "4k"], help="Preferred PBR texture resolution")
    fd.add_argument("--hdri-format", default="hdr", choices=["hdr", "exr"], help="Preferred HDRI file format")
    fd.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    fd.add_argument("--seed", type=int, default=42, help="Deterministic stratified sampling seed")

    mr = sub.add_parser(
        "make-rooms", help="Write random rooms for `gauge posterior dataset` to make training files of"
    )
    mr.add_argument("--out-dir", default="./rooms", help="A folder a room, each with its project.gauge")
    mr.add_argument("--count", type=int, default=400)
    mr.add_argument("--seed", type=int, default=0, help="The first room's seed; the next has the next")
    mr.add_argument("--frames", type=int, default=1, help="How many frames each is long")
    mr.add_argument("--width", type=int, default=256)
    mr.add_argument("--height", type=int, default=144)
    mr.add_argument("--open-share", type=float, default=0.25, help="The share without walls, under a sun")

    st = sub.add_parser(
        "study", help="Train sizes of the model on the same files for as long, and score each alike"
    )
    st.add_argument("--sizes", default="research", help=f"Comma-separated, each {sizes}")
    st.add_argument("--gpb2-dir", action="append", required=True, help="Folder to train on (repeatable)")
    st.add_argument(
        "--held-dir", action="append", required=True, help="Folder to score on, by its name (repeatable)"
    )
    st.add_argument("--seeds", default="1,2", help="Each size is trained from each; one run says little")
    st.add_argument("--stage1", type=int, default=800)
    st.add_argument("--stage2", type=int, default=0)
    st.add_argument("--stage3", type=int, default=0)
    st.add_argument("--batch-size", type=int, default=4)
    st.add_argument("--lr", type=float, default=6e-4)
    st.add_argument("--device", default="cpu")
    st.add_argument("--out", default=None, help="Where the whole study is written, as JSON")

    from glint.kaggle import add_kaggle_arguments

    kg = sub.add_parser(
        "kaggle",
        help="Run the unified Kaggle console pipeline (data sort, DDP train, .gmdl verify, bench)",
    )
    add_kaggle_arguments(kg)

    args = parser.parse_args(argv)
    if args.cmd == "kaggle":
        from glint.kaggle import run_from_args

        return run_from_args(args)
    if args.cmd == "study":
        from glint.study import study
        from glint.train import TrainConfig

        said = study(
            [size for size in args.sizes.split(",") if size],
            TrainConfig(
                stage1_steps=args.stage1,
                stage2_steps=args.stage2,
                stage3_steps=args.stage3,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
            ),
            sorted({p for folder in args.gpb2_dir for p in Path(folder).rglob("*.gpb2")}),
            {Path(folder).name: sorted(Path(folder).rglob("*.gpb2")) for folder in args.held_dir},
            seeds=[int(seed) for seed in args.seeds.split(",")],
            told=lambda run: print(json.dumps(run), flush=True),
        )
        if args.out:
            Path(args.out).write_text(json.dumps(said, indent=2), encoding="utf-8")
        for row in said["sizes"]:
            print(json.dumps(row), flush=True)
        return 0
    if args.cmd == "bench":
        from glint.bench import bench
        from glint.report import page

        said, looks = bench(
            args.gmdl,
            {Path(folder).name: sorted(Path(folder).rglob("*.gpb2")) for folder in args.held_dir},
            traced={
                Path(folder).name.replace("_", " "): {p.name: p for p in Path(folder).rglob("*.gpb2")}
                for folder in args.traced_dir
            },
            resolutions=[name for name in args.resolutions.split(",") if name],
            device=args.device,
            seconds=args.seconds,
            told=lambda row: print(json.dumps(row), flush=True),
        )
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "bench.json").write_text(json.dumps(said, indent=2), encoding="utf-8")
        (out / "report.html").write_text(page(said, looks), encoding="utf-8")
        print(f"{out / 'report.html'}", flush=True)
        return 0
    if args.cmd == "train":
        from glint.train import TrainConfig, configure_kaggle_runtime, train_glint

        world_sz = int(os.environ.get("WORLD_SIZE", "1")) if args.ddp else 1
        rank = int(os.environ.get("RANK", "0")) if args.ddp else 0
        if args.ddp or str(args.device).startswith("cuda"):
            configure_kaggle_runtime(num_workers=max(1, world_sz))

        gpb2_files: list[Path] | None = None
        if args.gpb2_dir:
            found_gpb2: list[Path] = []
            for entry in args.gpb2_dir:
                p = Path(entry)
                if p.is_file():
                    found_gpb2.append(p)
                elif p.is_dir():
                    found_gpb2.extend(sorted(p.rglob("*.gpb2")))
            gpb2_files = sorted(set(found_gpb2)) or None

        ema_matcher, report = train_glint(
            TrainConfig(
                preset=args.preset,
                stage1_steps=args.stage1,
                stage2_steps=args.stage2,
                stage3_steps=args.stage3,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                seq_frames=args.seq_frames,
                height=args.height,
                width=args.width,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
                seed=args.seed,
                rich_hdr_data=bool(args.rich_hdr),
                use_amp=not bool(args.no_amp),
                channels_last=not bool(args.no_channels_last),
                use_compile=bool(args.compile),
                gpu_data_synth=not bool(args.no_gpu_data_synth),
                prefetch_batches=args.prefetch_batches,
                image_cache_gb=args.image_cache_gb,
                log_every=args.log_every,
                val_every=args.val_every,
                ddp=bool(args.ddp),
                device=args.device,
                out_gmdl=args.out,
                init_checkpoint=args.init_checkpoint,
            ),
            gpb2_paths=gpb2_files,
            image_paths=args.image_dir,
            hdr_sampling_weight=args.hdr_weight,
            gpb2_mix_ratio=args.gpb2_mix,
        )
        if rank == 0:
            if args.out_pt:
                pt_path = Path(args.out_pt)
                pt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "preset": report["preset"],
                        "version": report["version"],
                        "config": ema_matcher.cfg.to_dict(),
                        "state_dict": {
                            k: v.detach().cpu().contiguous()
                            for k, v in ema_matcher.net.state_dict().items()
                        },
                    },
                    pt_path,
                )
            if args.report_json:
                rep_path = Path(args.report_json)
                rep_path.parent.mkdir(parents=True, exist_ok=True)
                rep_path.write_text(json.dumps(report), encoding="utf-8")
            if not args.report_json:
                print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "benchmark":
        from glint.benchmarks import run_all_benchmarks

        print(json.dumps(run_all_benchmarks(size=args.size), indent=2))
        return 0
    if args.cmd == "export":
        cfg = GlintConfig.preset(args.preset)
        matcher = GlintFlowMatcher(cfg)
        info = export_glint_to_gmdl(matcher.net, cfg, args.out, dtype=args.dtype)
        print(json.dumps({"path": info["path"], "sha256": info["sha256"], "bytes": info["bytes"]}, indent=2))
        return 0
    if args.cmd == "make-rooms":
        from glint.rooms import write_rooms

        rooms = write_rooms(
            args.out_dir,
            args.count,
            seed=args.seed,
            frames=args.frames,
            size=(args.width, args.height),
            open_share=args.open_share,
        )
        print(json.dumps({"rooms": len(rooms), "out_dir": str(args.out_dir)}, indent=2))
        return 0
    if args.cmd == "fetch-data":
        from glint.open_datasets import OpenFetchConfig, fetch_open_training_data

        sources = tuple(s.strip() for s in str(args.sources).split(",") if s.strip())
        counts: dict[str, int] = {}
        if args.counts:
            for pair in str(args.counts).split(","):
                pair = pair.strip()
                if not pair:
                    continue
                if "=" not in pair:
                    raise SystemExit(f"Invalid --counts entry {pair!r}; expected source=N")
                k, v = pair.split("=", 1)
                counts[k.strip()] = int(v.strip())
        summary = fetch_open_training_data(
            OpenFetchConfig(
                cache_dir=args.out_dir,
                sources=sources,
                counts=counts or None,
                hdri_resolution=args.hdri_res,
                texture_resolution=args.tex_res,
                hdri_format=args.hdri_format,
                max_workers=args.workers,
                seed=args.seed,
                verbose=True,
            )
        )
        print(json.dumps({k: v for k, v in summary.items() if k not in ("hdr_files", "sdr_files")}, indent=2))
        return 0
    return 1


def _main_entry() -> int:
    return cli_main()


try:
    from torch.distributed.elastic.multiprocessing.errors import record as _elastic_record
except Exception:  # pragma: no cover - optional elastic helper
    _main_entry_recorded = _main_entry
else:
    _main_entry_recorded = _elastic_record(_main_entry)


if __name__ == "__main__":
    raise SystemExit(_main_entry_recorded())
