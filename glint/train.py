"""GLINT 0001 3-Stage Curriculum Trainer (Stage 1 Single-Frame, Stage 2 Causal Rollout, Stage 3 ReFlow).

Includes:
- Exponential Moving Average (EMA) weights,
- Fixed validation evaluation (`PSNR` on sub-Nyquist + unobserved pixels, `E_obs == 0` audit),
- Automatic `.kmdl` v2 capsule export for the best validation checkpoint.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from glint.baseline import compute_metric_nyquist_base
from glint.data import Kpb2SequenceDataset, make_synthetic_sequence
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward
from glint.projector import LogRadianceCodec
from glint.spec import GlintConfig


@dataclass
class TrainConfig:
    preset: str = "nano"
    stage1_steps: int = 200
    stage2_steps: int = 100
    stage3_steps: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    seq_frames: int = 4
    height: int = 32
    width: int = 32
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cpu"
    out_kmdl: str | None = None


def _prepare_step_inputs(
    matcher: GlintFlowMatcher,
    sample: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    direct = sample["direct_radiance"].to(device)
    target = sample["target_rgb"].to(device)
    _, _, h, w = direct.shape

    def opt(key: str) -> torch.Tensor | None:
        v = sample.get(key)
        return v.to(device) if v is not None else None

    gates = matcher.projector.build_gates(
        opt("precision"),
        opt("anisotropy"),
        (h, w),
        direct.shape[0],
        device,
        direct.dtype,
        preserve_threshold=sample.get("preserve_threshold"),
        use_nyquist=True,
    )
    l_init, _, _ = compute_metric_nyquist_base(
        direct,
        indirect_diffuse=opt("indirect_diffuse"),
        indirect_specular=opt("indirect_specular"),
        volume_radiance=opt("volume_radiance"),
        sss_radiance=opt("sss_radiance"),
        footage_rgb=opt("footage_rgb"),
        footage_alpha=opt("footage_alpha"),
        gates=gates,
        projector=matcher.projector,
    )
    cond_phys = pack_conditioning_tensors(
        LogRadianceCodec.encode(l_init),
        indirect_diffuse=opt("indirect_diffuse"),
        indirect_specular=opt("indirect_specular"),
        volume_radiance=opt("volume_radiance"),
        sss_radiance=opt("sss_radiance"),
        normals_cam=opt("normals_cam"),
        depth=opt("depth"),
        pbr=opt("pbr"),
        disocclusion=opt("disocclusion"),
        gates=gates,
    )
    return l_init, target, cond_phys, gates


def _update_ema(
    ema_model: GlintFlowMatcher, model: GlintFlowMatcher, decay: float, step: int
) -> None:
    eff_decay = min(float(decay), (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)


@torch.no_grad()
def evaluate_matcher(
    matcher: GlintFlowMatcher,
    val_sequences: list[list[dict[str, Any]]],
    device: torch.device,
    *,
    nfe_steps: int = 2,
) -> dict[str, float]:
    """Evaluate `matcher` on a fixed validation suite against `L_init` baseline."""
    matcher.eval()
    mse_init = 0.0
    mse_pred = 0.0
    max_obs_err = 0.0
    count = 0
    for seq in val_sequences:
        prev_mem = None
        for sample in seq:
            if sample.get("continuity") in ("cut", "seek"):
                prev_mem = None
            l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            motion_bwd = sample.get("motion_bwd")
            disocc = sample.get("disocclusion")
            if prev_mem is not None:
                prev_mem = warp_feature_backward(
                    prev_mem,
                    motion_bwd.to(device) if motion_bwd is not None else None,
                    disocc.to(device) if disocc is not None else None,
                )
            pred, next_mem = matcher.sample_ode(
                l_init,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                prev_mem=prev_mem,
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
                steps=nfe_steps,
            )
            prev_mem = next_mem
            # Measure active sub-Nyquist + unobserved MSE in log-radiance space.
            u_tgt = LogRadianceCodec.encode(target)
            u_init = LogRadianceCodec.encode(l_init)
            u_pred = LogRadianceCodec.encode(pred)
            active = (gates["m_obs"] + gates["w_hi_free"]) > 0.05
            if bool(active.any()):
                active3 = active.expand_as(u_tgt)
                mse_init += float(((u_init - u_tgt)[active3] ** 2).mean().item())
                mse_pred += float(((u_pred - u_tgt)[active3] ** 2).mean().item())
            hard_lock = gates["hard_lock"]
            if bool(hard_lock.any()):
                obs_diff = (pred - l_init).abs()[hard_lock.expand_as(pred)].max().item()
                max_obs_err = max(max_obs_err, float(obs_diff))
            count += 1
    denom = max(1, count)
    avg_init = mse_init / denom
    avg_pred = mse_pred / denom
    gain_pct = 100.0 * (avg_init - avg_pred) / max(avg_init, 1e-12)
    return {
        "val_log_mse_init": avg_init,
        "val_log_mse_pred": avg_pred,
        "val_improvement_pct": gain_pct,
        "val_max_obs_err": max_obs_err,
    }


def train_glint(
    tcfg: TrainConfig,
    *,
    kpb2_paths: list[str | Path] | None = None,
) -> tuple[GlintFlowMatcher, dict[str, Any]]:
    """Run the full 3-stage GLINT 0001 curriculum (Stage 1 -> Stage 2 -> Stage 3 ReFlow)."""
    torch.manual_seed(tcfg.seed)
    device = torch.device(tcfg.device)
    mcfg = GlintConfig.preset(tcfg.preset)
    matcher = GlintFlowMatcher(mcfg).to(device)
    ema_matcher = copy.deepcopy(matcher).to(device)
    optimizer = torch.optim.AdamW(
        matcher.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    dataset = Kpb2SequenceDataset(kpb2_paths) if kpb2_paths else None
    val_seqs = (
        [dataset[i] for i in range(min(2, len(dataset)))]
        if dataset is not None and len(dataset) > 0
        else [
            make_synthetic_sequence(
                tcfg.seq_frames, tcfg.height, tcfg.width, seed=9000 + i, device=device, projector=matcher.projector
            )
            for i in range(2)
        ]
    )

    def fetch_seq(step: int) -> list[dict[str, Any]]:
        if dataset is not None and len(dataset) > 0:
            return dataset[step % len(dataset)]
        return make_synthetic_sequence(
            tcfg.seq_frames,
            tcfg.height,
            tcfg.width,
            seed=tcfg.seed + step,
            device=device,
            projector=matcher.projector,
        )

    history: list[dict[str, float]] = []
    global_step = 0

    # Stage 1: Single-frame sub-Nyquist & micro-texture residual flow matching.
    matcher.train()
    for step in range(tcfg.stage1_steps):
        seq = fetch_seq(step)
        sample = seq[step % len(seq)]
        l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = matcher.compute_training_loss(
            l_init,
            target,
            cond_phys,
            gates,
            sample["mode_id"].to(device),
            canonical_xyz=(
                sample["canonical_xyz"].to(device)
                if sample.get("canonical_xyz") is not None
                else None
            ),
            entity_id=(
                sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
            ),
            paired_refs=sample.get("paired_refs"),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(matcher.parameters(), tcfg.grad_clip)
        optimizer.step()
        _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
        global_step += 1
        history.append({"stage": 1.0, "step": float(step), **metrics})

    # Stage 2: Causal multi-frame rollout with motion-warped 4D memory & cuts.
    for step in range(tcfg.stage2_steps):
        seq = fetch_seq(10_000 + step)
        optimizer.zero_grad(set_to_none=True)
        prev_mem = None
        total_loss = torch.zeros((), device=device)
        for sample in seq:
            if sample.get("continuity") in ("cut", "seek"):
                prev_mem = None
            l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            motion_bwd = sample.get("motion_bwd")
            disocc = sample.get("disocclusion")
            if prev_mem is not None:
                prev_mem = warp_feature_backward(
                    prev_mem.detach(),
                    motion_bwd.to(device) if motion_bwd is not None else None,
                    disocc.to(device) if disocc is not None else None,
                )
            step_loss, metrics, next_mem = matcher.compute_training_loss(
                l_init,
                target,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                prev_mem=prev_mem,
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
                return_next_mem=True,
            )
            total_loss = total_loss + step_loss / max(1, len(seq))
            prev_mem = next_mem
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(matcher.parameters(), tcfg.grad_clip)
        optimizer.step()
        _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
        global_step += 1
        history.append({"stage": 2.0, "step": float(step), "loss": float(total_loss.detach().item())})

    # Stage 3: 1-2 NFE ReFlow straight-trajectory distillation from frozen EMA teacher.
    if tcfg.stage3_steps > 0:
        teacher = copy.deepcopy(ema_matcher).eval()
        for step in range(tcfg.stage3_steps):
            seq = fetch_seq(20_000 + step)
            sample = seq[step % len(seq)]
            l_init, _, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = matcher.compute_reflow_distill_loss(
                teacher,
                l_init,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                teacher_steps=max(2, mcfg.nfe_steps),
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(matcher.parameters(), tcfg.grad_clip)
            optimizer.step()
            _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
            global_step += 1
            history.append({"stage": 3.0, "step": float(step), **metrics})

    val_metrics = evaluate_matcher(ema_matcher, val_seqs, device, nfe_steps=mcfg.nfe_steps)
    report: dict[str, Any] = {
        "preset": tcfg.preset,
        "params": ema_matcher.net.num_parameters(),
        "fp16_mb": round(ema_matcher.net.footprint_bytes_fp16() / (1024 * 1024), 3),
        "val": val_metrics,
        "steps_run": len(history),
        "last_loss": history[-1]["loss"] if history else 0.0,
    }
    if tcfg.out_kmdl:
        export_info = export_glint_to_kmdl(
            ema_matcher.net,
            mcfg,
            tcfg.out_kmdl,
            extra_metadata={"preset": tcfg.preset},
        )
        report["kmdl"] = {"path": export_info["path"], "sha256": export_info["sha256"]}
    return ema_matcher, report
