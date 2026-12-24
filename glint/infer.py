"""Pure in-process GLINT optical inference runner for offline `.kpb2` benchmarking and parity checks.

Runtime inference in Industrial Kerf executes natively inside Rust/WGPU (`crates/compute/kerf-glint`).
This module retains only the pure in-process PyTorch evaluation adapter (`GlintPosteriorAdapter`) used
by `glint bench`, offline `.kpb2` validation, and PyTorch <-> Rust/WGPU parity verification.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from glint import kpb2
from glint.baseline import compute_metric_nyquist_base, nothing_drawn, observed_with_light, open_share
from glint.canonical_ref import PairedRefTensor
from glint.data import effective_policy, is_precision_weighted_anisotropy, normalize_anisotropy_by_precision
from glint.flow import GlintFlowMatcher
from glint.kmdl import load_glint_from_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward, warp_unit_noise_backward
from glint.projector import LogRadianceCodec
from glint.spec import (
    GLINT_MODES,
    GLINT_MODEL_VERSION,
    GLINT_OPTIONAL_TENSORS,
    GLINT_OUTPUT_TENSORS,
    GLINT_REQUIRED_TENSORS,
    MODE_TO_ID,
    GlintConfig,
)


class Refused(Exception):
    """Frame or `.kpb2` input refusal raised on invalid shapes or missing required tensors."""


class GlintPosteriorAdapter:
    """In-process PyTorch optical inference runner for `.kpb2` benchmarking and parity verification."""

    NAME = "glint"

    def __init__(
        self,
        cfg: GlintConfig | None = None,
        *,
        kmdl_path: str | Path | None = None,
        device: str | torch.device | None = None,
        amp: bool = False,
    ) -> None:
        self.amp = bool(amp)  # The net in half precision, on CUDA.
        dev_str = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev_str)
        self.checkpoint_loaded = False

        if kmdl_path is not None and str(kmdl_path).strip() != "":
            k_path = Path(kmdl_path)
            if not k_path.is_file():
                raise FileNotFoundError(f"GLINT .kmdl checkpoint not found: {k_path}")
            loaded_cfg, state_dict, _ = load_glint_from_kmdl(k_path, device=self.device)
            self.cfg = loaded_cfg
            self.matcher = GlintFlowMatcher(self.cfg).to(self.device)
            missing, _ = self.matcher.net.load_state_dict(state_dict, strict=False)
            if missing:
                raise ValueError(
                    f"incompatible GLINT .kmdl checkpoint `{k_path}` missing {len(missing)} keys (e.g. {missing[:3]})"
                )
            self.checkpoint_loaded = True
        else:
            preset = os.environ.get("GLINT_PRESET", "research")
            self.cfg = cfg or GlintConfig.preset(preset)
            self.matcher = GlintFlowMatcher(self.cfg).to(self.device)
        self.matcher.eval()

    @property
    def capabilities(self) -> dict[str, Any]:
        return {
            "name": self.NAME,
            "about": (
                f"GLINT {GLINT_MODEL_VERSION}: Geometric Log-radiance Invariant Nyquist Transport "
                "(exact SPD Metric-Nyquist null-space projector, FNO-2D bottleneck, canonical_xyz "
                "paired_refs cross-attention, 1-4 NFE ODE, bit-exact observed-pixel lock)"
            ),
            "modes": list(GLINT_MODES),
            "max_size": [4096, 4096],
            "required": list(GLINT_REQUIRED_TENSORS),
            "optional": list(GLINT_OPTIONAL_TENSORS),
            "outputs": list(GLINT_OUTPUT_TENSORS),
            "extra": {
                "version": GLINT_MODEL_VERSION,
                "params": self.matcher.net.num_parameters(),
                "default_nfe": self.cfg.nfe_steps,
                "device": str(self.device),
                "checkpoint_loaded": self.checkpoint_loaded,
                "linear_hdr_tangent": self.cfg.linear_hdr_tangent,
                "strang_fix_ewa": self.cfg.strang_fix_ewa,
                "fisher_exposure_norm": self.cfg.fisher_exposure_norm,
                "dual_woodbury_proj": self.cfg.dual_woodbury_proj,
                "frozen_tangent_bridge": self.cfg.frozen_tangent_bridge,
                "gn_retract_steps": self.cfg.gn_retract_steps,
                "trust": list(self.cfg.trust),
            },
        }

    def new_state(self) -> dict[str, Any]:
        return {"mem": None, "raw_noise": None, "frames": 0, "bank": {}}

    def _decode_tensor(
        self,
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        name: str,
        height: int,
        width: int,
        channels: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        if name not in tensors:
            return None
        entry, data = tensors[name]
        if entry["shape"] != [1, height, width, channels]:
            raise Refused(f"`{name}` is not one frame of {width}x{height}x{channels}")
        arr = kpb2.unpack_array(entry["dtype"], data, [1, height, width, channels])
        if dtype.is_floating_point:
            ten = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
        else:
            ten = torch.from_numpy(np.array(arr, dtype=np.int64, copy=True))
        return ten.permute(0, 3, 1, 2).contiguous().to(device=self.device, dtype=dtype)

    def _resolve_paired_refs(
        self,
        stream_c: dict[str, Any],
        ref_reader: Any | None,
    ) -> list[PairedRefTensor]:
        if ref_reader is None:
            return []
        out: list[PairedRefTensor] = []
        for pref in stream_c.get("paired_refs") or []:
            size = pref.get("size")
            if not size or len(size) != 2:
                continue
            rw, rh = int(size[0]), int(size[1])
            rgb_raw = ref_reader(pref.get("ref_rgb"))
            xyz_raw = ref_reader(pref.get("ref_canonical_xyz"))
            if rgb_raw is None or xyz_raw is None:
                continue
            rgb_arr = kpb2.unpack_array("f16", rgb_raw, [1, rh, rw, 3]).astype(np.float32)
            xyz_arr = kpb2.unpack_array("f32", xyz_raw, [1, rh, rw, 3]).astype(np.float32)
            mask_t = None
            mask_sha = pref.get("ref_mask")
            if mask_sha:
                m_raw = ref_reader(mask_sha)
                if m_raw is not None:
                    m_arr = kpb2.unpack_array("u8", m_raw, [1, rh, rw, 1]).astype(np.float32) / 255.0
                    mask_t = torch.from_numpy(m_arr).permute(0, 3, 1, 2).contiguous().to(self.device)
            out.append(
                PairedRefTensor(
                    entity_id=int(pref.get("entity_id", 0)),
                    ref_rgb=torch.from_numpy(rgb_arr).permute(0, 3, 1, 2).contiguous().to(self.device),
                    ref_canonical_xyz=torch.from_numpy(xyz_arr).permute(0, 3, 1, 2).contiguous().to(self.device),
                    ref_mask=mask_t,
                )
            )
        return out

    def step(
        self,
        state: dict[str, Any],
        stream_c: dict[str, Any],
        continuity: str,
        size: tuple[int, int],
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        *,
        ref_reader: Any | None = None,
    ) -> tuple[list[dict[str, Any]], float | None, dict[str, Any]]:
        width, height = int(size[0]), int(size[1])
        if "direct_radiance" not in tensors:
            raise Refused("frame is missing required `direct_radiance` tensor")

        flushed = continuity in ("cut", "seek")
        if flushed:
            state["mem"] = None
            state["raw_noise"] = None
            state["frames"] = 0

        direct_t = self._decode_tensor(tensors, "direct_radiance", height, width, 3)
        ind_diff_t = self._decode_tensor(tensors, "indirect_diffuse", height, width, 3)
        ind_spec_t = self._decode_tensor(tensors, "indirect_specular", height, width, 3)
        vol_t = self._decode_tensor(tensors, "volume_radiance", height, width, 3)
        sss_t = self._decode_tensor(tensors, "sss_radiance", height, width, 3)
        albedo_t = self._decode_tensor(tensors, "albedo", height, width, 3)
        footage_t = self._decode_tensor(tensors, "footage_rgb", height, width, 3)
        alpha_t = self._decode_tensor(tensors, "footage_alpha", height, width, 1)
        normals_t = self._decode_tensor(tensors, "normals_cam", height, width, 3)
        depth_t = self._decode_tensor(tensors, "depth", height, width, 1)
        pbr_t = self._decode_tensor(tensors, "pbr", height, width, 4)
        precision_t = self._decode_tensor(tensors, "precision", height, width, 1)
        anisotropy_t = self._decode_tensor(tensors, "anisotropy", height, width, 3)
        motion_bwd_t = self._decode_tensor(tensors, "motion_bwd", height, width, 2)
        # Of what is remembered, which a cut leaves nothing of: 0 there, as in training.
        disocc_t = None if flushed else self._decode_tensor(tensors, "disocclusion", height, width, 1)
        canon_t = self._decode_tensor(tensors, "canonical_xyz", height, width, 3)
        entity_t = self._decode_tensor(tensors, "entity_id", height, width, 1, dtype=torch.long)

        policy = effective_policy(stream_c)
        mode = str(policy.get("mode", "forward"))
        mode_idx = MODE_TO_ID.get(mode, 0)
        threshold = policy.get("preserve_observed_min_precision")
        use_nyquist = bool(policy.get("use_metric_nyquist_gating", True))
        direct_is_beauty = bool(policy.get("direct_radiance_is_beauty", False))
        harmonize_obs = bool(policy.get("harmonize_delta_on_observed", False))
        if bool(policy.get("anisotropy_is_precision_weighted", False)):
            anisotropy_t = normalize_anisotropy_by_precision(anisotropy_t, precision_t)
        nfe = int(policy.get("glint_nfe", policy.get("bridge_nfe", self.cfg.nfe_steps)))
        noise_scale_raw = policy.get("glint_noise_scale")
        noise_scale = float(noise_scale_raw) if noise_scale_raw is not None else None

        gates = self.matcher.projector.build_gates(
            precision_t,
            anisotropy_t,
            (height, width),
            1,
            self.device,
            torch.float32,
            preserve_threshold=threshold,
            use_nyquist=use_nyquist,
        )

        obs_filtered = bool(policy.get("y_obs_already_filtered", False))
        l_init_t, conf_t, base_info = compute_metric_nyquist_base(
            direct_t,
            indirect_diffuse=ind_diff_t,
            indirect_specular=ind_spec_t,
            volume_radiance=vol_t,
            sss_radiance=sss_t,
            footage_rgb=footage_t,
            footage_alpha=alpha_t,
            gates=gates,
            projector=self.matcher.projector,
            mode=mode,
            direct_is_beauty=direct_is_beauty,
            harmonize_delta_on_observed=harmonize_obs,
            y_obs_already_filtered=obs_filtered,
        )
        gates["open"] = open_share(depth_t)
        gates["nothing"] = nothing_drawn(
            l_init_t,
            depth_t,
            gates=gates,
            mode=mode,
            footage_rgb=footage_t,
            footage_alpha=alpha_t,
        )

        cond_phys = pack_conditioning_tensors(
            LogRadianceCodec.encode(l_init_t),
            indirect_diffuse=ind_diff_t,
            indirect_specular=ind_spec_t,
            volume_radiance=vol_t,
            sss_radiance=sss_t,
            albedo=albedo_t,
            normals_cam=normals_t,
            depth=depth_t,
            pbr=pbr_t,
            disocclusion=disocc_t,
            gates=gates,
        )

        prev_mem = state["mem"]
        if prev_mem is not None and tuple(prev_mem.shape[-2:]) == (height, width):
            prev_mem = warp_feature_backward(prev_mem, motion_bwd_t, disocc_t)
        else:
            prev_mem = None

        prev_raw_noise = state.get("raw_noise")
        warped_noise = None
        if prev_raw_noise is not None and tuple(prev_raw_noise[0].shape[-2:]) == (height, width):
            warped_noise = (
                warp_unit_noise_backward(prev_raw_noise[0], motion_bwd_t, disocc_t),
                warp_unit_noise_backward(prev_raw_noise[1], motion_bwd_t, disocc_t),
            )

        paired_refs = self._resolve_paired_refs(stream_c, ref_reader)
        retract_obs = None
        if footage_t is not None and not (mode == "harmonize" and harmonize_obs):
            retract_obs = observed_with_light(
                footage_t,
                [ind_diff_t, ind_spec_t, vol_t, sss_t],
                mode=mode,
                gates=gates,
                projector=self.matcher.projector,
                y_obs_already_filtered=obs_filtered,
            )
        out_rgb_t, next_mem, next_raw_noise = self.matcher.sample_ode(
            l_init_t,
            cond_phys,
            gates,
            torch.tensor([mode_idx], device=self.device, dtype=torch.long),
            prev_mem=prev_mem,
            canonical_xyz=canon_t,
            entity_id=entity_t,
            paired_refs=paired_refs,
            steps=nfe,
            y_obs_linear=retract_obs,
            y_obs_already_filtered=obs_filtered,
            noise_scale=noise_scale,
            raw_noise_pair=warped_noise,
            return_raw_noise=True,
            use_amp=self.amp,
        )

        if continuity not in ("drag_preview", "edit_delta"):
            state["mem"] = next_mem
            state["raw_noise"] = next_raw_noise
            state["frames"] += 1

        # Zero-copy NumPy f16 packing + bit-exact observed-pixel copy on hard-locked mask.
        out_np = out_rgb_t.detach().cpu().permute(0, 2, 3, 1).numpy().astype(np.float16)
        conf_np = conf_t.detach().cpu().permute(0, 2, 3, 1).numpy().astype(np.float16)

        hard_lock_np = gates["hard_lock"].detach().cpu().numpy()[0, 0]  # [H, W] bool
        apply_hard_copy = (
            "footage_rgb" in tensors
            and threshold is not None
            and precision_t is not None
            and not (mode == "harmonize" and harmonize_obs)
        )
        preserved_count = 0
        rms: float | None = None
        if apply_hard_copy:
            foot_entry, foot_raw = tensors["footage_rgb"]
            foot_dt = str(foot_entry.get("dtype", "f16")).lower()
            foot_arr = kpb2.unpack_array(foot_dt, foot_raw, [1, height, width, 3])
            footage_f16 = foot_arr if foot_dt == "f16" else foot_arr.astype(np.float16)
            out_u16 = out_np.view(np.uint16).copy()
            foot_u16 = np.ascontiguousarray(footage_f16).view(np.uint16)
            out_u16[0, hard_lock_np, :] = foot_u16[0, hard_lock_np, :]
            rgb_bytes = np.ascontiguousarray(out_u16).tobytes()
            preserved_count = int(hard_lock_np.sum())
            rms = 0.0
        else:
            rgb_bytes = np.ascontiguousarray(out_np).tobytes()
            if threshold is not None and footage_t is not None and precision_t is not None:
                obs_mask = (precision_t >= float(threshold)).expand_as(out_rgb_t)
                if bool(obs_mask.any()):
                    diff = (out_rgb_t - footage_t)[obs_mask]
                    finite = diff[torch.isfinite(diff)]
                    rms = float(math.sqrt(float((finite * finite).mean().item()))) if finite.numel() else 0.0
                else:
                    rms = 0.0

        for entity in stream_c.get("entities") or []:
            if isinstance(entity, dict) and "inst_id" in entity:
                state["bank"].setdefault(f"inst:{entity['inst_id']}", {"seen": 0})["seen"] += 1
        for ref in stream_c.get("paired_refs") or []:
            if isinstance(ref, dict) and "ref_rgb" in ref:
                state["bank"].setdefault(f"ref:{ref['ref_rgb']}", {"seen": 0})["seen"] += 1

        outputs = [
            {
                "name": "hdr_linear_rgb",
                "dtype": "f16",
                "shape": [1, height, width, 3],
                "data": rgb_bytes,
            },
            {
                "name": "confidence",
                "dtype": "f16",
                "shape": [1, height, width, 1],
                "data": np.ascontiguousarray(conf_np).tobytes(),
            },
        ]
        said = {
            "glint": {
                "version": GLINT_MODEL_VERSION,
                "flushed": flushed,
                "short_term_frames": state["frames"],
                "long_term_entries": len(state["bank"]),
                "preserved_pixels": preserved_count,
                "paired_refs_used": len(paired_refs),
                "nfe": nfe,
                "checkpoint_loaded": self.checkpoint_loaded,
                "base": base_info,
            }
        }
        return outputs, rms, said

    def run_kpb2_file(self, body: bytes) -> bytes:
        """Run offline `.kpb2` file batch inference in-process and return an encoded `.kpb2` file."""
        container = kpb2.parse(body, expected_kind="file")
        container.verify_hashes()
        manifest = container.manifest
        n_frames_raw = manifest.get("frames")
        size_raw = manifest.get("size")
        if not isinstance(n_frames_raw, int) or n_frames_raw <= 0:
            raise Refused("file manifest `frames` must be a positive integer")
        if not (
            isinstance(size_raw, list)
            and len(size_raw) == 2
            and all(isinstance(s, int) and s > 0 for s in size_raw)
        ):
            raise Refused("file manifest `size` must be `[width, height]` of positive ints")
        n_frames = n_frames_raw
        width, height = size_raw[0], size_raw[1]
        stream_cs = manifest.get("stream_c")
        if not isinstance(stream_cs, list) or len(stream_cs) != n_frames:
            raise Refused("file must contain one Stream C per frame")

        held_refs = {
            kpb2.sha256_hex(data): data
            for ref_row in container.references()
            for data in ref_row.values()
        }

        def reader(sha: str | None) -> bytes | None:
            return held_refs.get(sha) if sha else None

        state = self.new_state()
        aniso_weighted = is_precision_weighted_anisotropy(manifest)
        out_specs: list[tuple[str, str, list[int]]] = []
        out_chunks: dict[str, list[bytes]] = {}
        frame_meta: list[dict[str, Any]] = []
        for t in range(n_frames):
            sc = stream_cs[t]
            if not isinstance(sc, dict) or not isinstance(sc.get("clock"), dict):
                raise Refused(f"frame {t} Stream C missing `clock` object")
            cont = sc["clock"].get("continuity")
            if cont not in kpb2.CONTINUITY_CODE:
                raise Refused(f"frame {t} invalid clock continuity `{cont}`")
            sc_eff = sc
            if aniso_weighted:
                pol = dict(sc.get("policy") or {})
                pol.setdefault("anisotropy_is_precision_weighted", True)
                sc_eff = {**sc, "policy": pol}
            tensors: dict[str, tuple[dict[str, Any], bytes]] = {}
            for entry in container.entries:
                if kpb2.SPEC.get(entry["name"], {}).get("stream") == "reference":
                    continue
                one = dict(entry, shape=[1] + list(entry["shape"][1:]))
                one_len = kpb2.byte_length(entry["dtype"], one["shape"])
                raw = container.data(entry["name"])
                tensors[entry["name"]] = (one, raw[t * one_len : (t + 1) * one_len])
            started = time.perf_counter()
            outputs, rms, extra = self.step(
                state,
                sc_eff,
                cont,
                (width, height),
                tensors,
                ref_reader=reader,
            )
            for out_t in outputs:
                tname = str(out_t["name"])
                if tname not in out_chunks:
                    out_specs.append((tname, str(out_t["dtype"]), list(out_t["shape"][1:])))
                    out_chunks[tname] = []
                out_chunks[tname].append(out_t["data"])
            frame_meta.append(
                {
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "observed_consistency_rms": rms,
                    "extra": extra,
                }
            )
        out_manifest = {
            "frames": n_frames,
            "size": [width, height],
            "stream_c": stream_cs,
            "extra": {"model": self.NAME, "frames": frame_meta},
        }
        return kpb2.encode(
            "file",
            out_manifest,
            [
                {
                    "name": tname,
                    "dtype": dt,
                    "shape": [n_frames, *tail_shape],
                    "data": b"".join(out_chunks[tname]),
                }
                for tname, dt, tail_shape in out_specs
            ],
        )
