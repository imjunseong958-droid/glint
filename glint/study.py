"""What a size of GLINT is worth: each trained on the same files for as long, then scored alike.

With the research model alone it is the quick benchmark an idea is judged by. With larger ones
beside it, it says how much growing the model still gains, and so what `GlintConfig.scaled` is to be.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn

from glint.data import Kpb2SequenceDataset
from glint.flow import GlintFlowMatcher
from glint.spec import GLINT_COND_PHYS_CHANNELS, GlintConfig
from glint.train import TrainConfig, evaluate_matcher, train_glint

FULL_HD = 1920 * 1080


def gmacs_full_hd(cfg: GlintConfig) -> float:
    """Billions of multiplications one evaluation of the net takes at 1080p, its convolutions alone."""
    net = GlintFlowMatcher(cfg).net.eval()
    counted = 0

    def count(conv: nn.Module, _inputs: Any, made: torch.Tensor) -> None:
        nonlocal counted
        counted += made.shape[-1] * made.shape[-2] * conv.weight.numel()

    for module in net.modules():
        if isinstance(module, nn.Conv2d):
            module.register_forward_hook(count)
    side = 64
    with torch.no_grad():
        net(
            torch.zeros(1, 3, side, side),
            torch.zeros(1),
            torch.zeros(1, GLINT_COND_PHYS_CHANNELS, side, side),
            torch.zeros(1, dtype=torch.long),
        )
    return counted * FULL_HD / side**2 / 1e9


def score(matcher: GlintFlowMatcher, files: Sequence[str | Path]) -> dict[str, float | int]:
    """How far from its target each file's frames are, as a share of their light: the mean over files.

    `engine_pct` is the engine's own picture, what a model has to be nearer than; `better` counts the
    files where it is.
    """
    device = next(matcher.parameters()).device
    scenes = Kpb2SequenceDataset(list(files))
    engine, model, better = 0.0, 0.0, 0
    for at in range(len(scenes)):
        said = evaluate_matcher(
            matcher, [scenes[at]], device, nfe_steps=matcher.cfg.nfe_steps
        )
        engine += said["val_engine_err_pct"]
        model += said["val_model_err_pct"]
        better += said["val_model_err_pct"] < said["val_engine_err_pct"]
    count = max(1, len(scenes))
    return {
        "engine_pct": round(engine / count, 3),
        "model_pct": round(model / count, 3),
        "better": better,
        "files": len(scenes),
    }


def gain_per_doubling(small: tuple[int, float], large: tuple[int, float]) -> float:
    """The share of the error, in percent, that twice the parameters take off, between two sizes."""
    doublings = math.log2(large[0] / small[0])
    return 100.0 * (1.0 - (large[1] / small[1]) ** (1.0 / doublings))


def study(
    sizes: Sequence[str],
    train: TrainConfig,
    train_files: Sequence[str | Path],
    held: dict[str, Sequence[str | Path]],
    *,
    seeds: Sequence[int] = (1,),
    told: Callable[[dict[str, Any]], None] = lambda _run: None,
    **more: Any,
) -> dict[str, Any]:
    """Train each of `sizes` from each of `seeds`, and score it on each set of `held`.

    `more` goes to `train_glint`. The sizes come back smallest first, each with its mean over the
    seeds and what a doubling of the parameters took off the error since the size before.
    """
    trained_on = {Path(p).resolve() for p in train_files}
    for name, files in held.items():
        if not files:
            raise ValueError(f"no files to score on in `{name}`")
        if any(Path(p).resolve() in trained_on for p in files):
            raise ValueError(f"`{name}` has files that are trained on")
    runs, rows = [], []
    for size in sizes:
        cfg = GlintConfig.preset(size)
        params = GlintFlowMatcher(cfg).net.num_parameters()
        scores = []
        for seed in seeds:
            matcher, report = train_glint(
                replace(train, preset=size, seed=int(seed), init_checkpoint=None, out_kmdl=None),
                kpb2_paths=list(train_files),
                **more,
            )
            matcher.eval()
            scores.append({name: score(matcher, files) for name, files in held.items()})
            runs.append({"size": size, "seed": int(seed), "sec": round(report["wall_sec"], 1), **scores[-1]})
            told(runs[-1])
        rows.append(
            {
                "size": size,
                "params": params,
                "gmacs_1080p": round(gmacs_full_hd(cfg), 1),
                "engine_pct": {name: scores[0][name]["engine_pct"] for name in held},
                "model_pct": {
                    name: round(sum(s[name]["model_pct"] for s in scores) / len(scores), 3)
                    for name in held
                },
            }
        )
    rows.sort(key=lambda row: row["params"])
    for before, row in zip(rows, rows[1:]):
        if row["params"] > before["params"]:
            row["gain_per_doubling_pct"] = {
                name: round(
                    gain_per_doubling(
                        (before["params"], before["model_pct"][name]),
                        (row["params"], row["model_pct"][name]),
                    ),
                    1,
                )
                for name in held
            }
    return {"sizes": rows, "runs": runs}
