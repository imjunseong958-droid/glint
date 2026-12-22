"""How near a picture is to its target, by the measures rendering papers report.

Pictures are linear light, `[H, W, 3]` float32 arrays. PSNR, SSIM, tPSNR and LDR-FLIP are of what a
screen would show (`shown`), relMSE and SMAPE of the light itself, and HDR-FLIP goes through the
exposures itself. FLIP is NVIDIA's own code and OIDN Intel's (`pip install glint-posterior[bench]`);
without them their rows are left out.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np

# Which way is better, and how each is written.
METRICS: dict[str, dict[str, Any]] = {
    "err_pct": {"name": "Error", "unit": "% of the light", "up": False, "digits": 2},
    "hdr_flip": {"name": "HDR-FLIP", "unit": "", "up": False, "digits": 4},
    "ldr_flip": {"name": "LDR-FLIP", "unit": "", "up": False, "digits": 4},
    "psnr": {"name": "PSNR", "unit": "dB", "up": True, "digits": 2},
    "ssim": {"name": "SSIM", "unit": "", "up": True, "digits": 4},
    "relmse": {"name": "relMSE", "unit": "", "up": False, "digits": 5},
    "smape": {"name": "SMAPE", "unit": "%", "up": False, "digits": 2},
    "tpsnr": {"name": "tPSNR", "unit": "dB", "up": True, "digits": 2},
}
MIDDLE_GRAY = 0.18
# Keeps a black pixel from counting for more than the rest, on light exposed to middle gray.
EPSILON = 1e-2
SSIM_RADIUS, SSIM_SIGMA = 5, 1.5


def have(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def exposure(target: np.ndarray) -> float:
    """What the light is multiplied by for its log-average, where there is any, to be middle gray."""
    y = target @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lit = y[y > 1e-6]
    return float(MIDDLE_GRAY / np.exp(np.log(lit).mean())) if lit.size else 1.0


def shown(light: np.ndarray) -> np.ndarray:
    """Exposed light as a screen shows it: Narkowicz's fit of the ACES curve, then sRGB's."""
    x = np.maximum(light, 0.0)
    x = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """In dB, of pictures from 0 to 1. Capped at 100, which two that are the same get."""
    mse = float(((a.astype(np.float64) - b) ** 2).mean())
    return min(100.0, -10.0 * math.log10(mse)) if mse > 0.0 else 100.0


def _blur(x: np.ndarray) -> np.ndarray:
    """Wang's 11x11 Gaussian window, where it fits whole."""
    at = np.arange(-SSIM_RADIUS, SSIM_RADIUS + 1)
    w = np.exp(-0.5 * (at / SSIM_SIGMA) ** 2)
    w /= w.sum()
    for axis in (0, 1):
        x = np.lib.stride_tricks.sliding_window_view(x, len(w), axis=axis) @ w
    return x


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity (Wang et al. 2004) of pictures from 0 to 1, the mean over channels."""
    if min(a.shape[:2]) <= 2 * SSIM_RADIUS:
        raise ValueError("a picture is smaller than SSIM's 11x11 window")
    a, b = a.astype(np.float64), b.astype(np.float64)
    ma, mb = _blur(a), _blur(b)
    va, vb, both = _blur(a * a) - ma * ma, _blur(b * b) - mb * mb, _blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return float((((2 * ma * mb + c1) * (2 * both + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def flip(target: np.ndarray, made: np.ndarray, *, hdr: bool, seen: bool = False) -> Any:
    """NVIDIA's FLIP at its default distance: the mean error, or its map in colour when `seen`."""
    import flip_evaluator

    picture, mean, _ = flip_evaluator.evaluate(
        np.ascontiguousarray(target, np.float32),
        np.ascontiguousarray(made, np.float32),
        "HDR" if hdr else "LDR",
        applyMagma=seen,
        computeMeanError=not seen,
    )
    return np.asarray(picture) if seen else float(mean)


def denoised(light: np.ndarray, albedo: np.ndarray | None, normal: np.ndarray | None) -> np.ndarray:
    """What Intel's Open Image Denoise makes of a picture, given the same surfaces GLINT is."""
    import pyoidn

    if albedo is None and normal is not None:
        albedo = np.ones_like(light)  # It takes normals only beside an albedo.
    guides = [None if g is None else np.ascontiguousarray(g, np.float32) for g in (albedo, normal)]
    return pyoidn.denoise(np.ascontiguousarray(light, np.float32), *guides, hdr=True)


def compare(target: np.ndarray, made: np.ndarray, scale: float) -> dict[str, float]:
    """One frame by every measure but tPSNR, with the light multiplied by `scale` to be exposed."""
    t, m = np.maximum(target, 0.0) * scale, np.maximum(made, 0.0) * scale
    on, screen = shown(t), shown(m)
    said = {
        "err_pct": 100.0 * float(np.abs(m - t).sum()) / max(1e-12, float(t.sum())),
        "psnr": psnr(on, screen),
        "ssim": ssim(on, screen),
        "relmse": float(((m - t) ** 2 / (t**2 + EPSILON)).mean()),
        "smape": 100.0 * float((np.abs(m - t) / (m + t + EPSILON)).mean()),
    }
    if have("flip_evaluator"):
        said["hdr_flip"] = flip(t, m, hdr=True)
        said["ldr_flip"] = flip(on, screen, hdr=False)
    return said


def compare_sequence(target: list[np.ndarray], made: list[np.ndarray]) -> dict[str, float]:
    """A sequence by every measure, all of it at the first target's exposure.

    tPSNR is the PSNR of how each frame differs from the one before it: what flickers, or drags
    behind, is told from what is only wrong the same way in every frame.
    """
    scale = exposure(target[0])
    each = [compare(t, m, scale) for t, m in zip(target, made)]
    said = {name: float(np.mean([frame[name] for frame in each])) for name in each[0]}
    if len(target) > 1:
        on, screen = ([shown(f * scale) for f in frames] for frames in (target, made))
        moves = [(b - a, d - c) for a, b, c, d in zip(on, on[1:], screen, screen[1:])]
        said["tpsnr"] = float(np.mean([psnr(a, b) for a, b in moves]))
    return said
