"""`glint bench` as one page to read: charts, tables and pictures, with nothing to install or load.

`curves` alone is what a notebook shows while a model still trains.
"""

from __future__ import annotations

import base64
from html import escape
import json
import math
import struct
from typing import Any, Callable, Sequence
import zlib

import numpy as np

from glint import metrics

W, H = 640, 300
LEFT, RIGHT, TOP, BOTTOM = 48, 64, 12, 40
STAGE_NAMES = {
    "read": "Reading the frame",
    "net": "The net",
    "projector": "The projector",
    "write": "Writing the picture",
}
FRAME_BUDGETS = (("60 fps", 1000 / 60), ("24 fps", 1000 / 24))

STYLE = """
.glint { color-scheme: light; --surface: #ffffff; --card: #ffffff; --ink: #191919; --soft: #666666;
  --line: #e9e9e9; --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --s5: #ee7fac;
  --s6: #008a17; --s7: #6a4ce2; --s8: #ec4647; --other: #a8a8a8;
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink);
  background: var(--surface); max-width: 1120px; margin: 0 auto; padding: 32px 24px; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .glint { color-scheme: dark;
  --surface: #191919; --card: #191919; --ink: #efefef; --soft: #9c9c9c; --line: #333333; --s1: #338ced;
  --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef; --s8: #eb6263;
  --other: #6f6f6f; } }
:root[data-theme="dark"] .glint { color-scheme: dark;
  --surface: #191919; --card: #191919; --ink: #efefef; --soft: #9c9c9c; --line: #333333; --s1: #338ced;
  --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef; --s8: #eb6263;
  --other: #6f6f6f; }
.glint * { box-sizing: border-box; }
.glint h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; font-weight: 650; }
.glint h2 { font-size: 18px; margin: 44px 0 12px; font-weight: 650; }
.glint p { margin: 0 0 12px; color: var(--soft); max-width: 72ch; }
.glint .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 24px;
  margin: 24px 0 0; padding: 20px 0; border-block: 1px solid var(--line); }
.glint .tile b { display: block; font-size: 30px; line-height: 1.2; font-weight: 650; }
.glint .tile span { display: block; color: var(--soft); }
.glint .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr));
  gap: 32px; }
.glint figure { margin: 0; min-width: 0; position: relative; }
.glint figcaption { display: flex; flex-wrap: wrap; gap: 4px 16px; justify-content: space-between;
  margin-bottom: 8px; font-size: 15px; }
.glint .legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 13px; color: var(--ink); }
.glint .key { display: inline-block; width: 18px; height: 2px; vertical-align: middle; margin-right: 6px; }
.glint .box { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }
.glint svg { display: block; width: 100%; height: auto; overflow: visible; }
.glint svg text { fill: var(--soft); font-size: 12px; }
.glint svg text.value { fill: var(--ink); }
.glint .grid { stroke: var(--line); stroke-width: 1; }
.glint .budget { stroke: var(--soft); stroke-width: 1.5; stroke-dasharray: 6 4; }
.glint .cross { stroke: var(--soft); stroke-width: 1; visibility: hidden; }
.glint .tip { position: absolute; pointer-events: none; visibility: hidden; background: var(--card);
  border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font-size: 13px; white-space: nowrap;
  box-shadow: 0 2px 10px rgb(0 0 0 / .12); z-index: 2; }
.glint .tip b { font-weight: 650; margin-right: 6px; }
.glint .tip span { color: var(--soft); }
.glint .bars { display: grid; grid-template-columns: max-content 1fr; gap: 8px 12px; align-items: center; }
.glint .bars div { display: flex; align-items: center; gap: 8px; min-width: 0; }
.glint .bars i { display: block; height: 16px; border-radius: 0 4px 4px 0; min-width: 2px; }
.glint .parts { display: flex; gap: 2px; height: 28px; }
.glint .parts i { display: block; border-radius: 4px; min-width: 0; }
.glint .wide { overflow-x: auto; }
.glint table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
.glint th, .glint td { text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--line);
  white-space: nowrap; }
.glint th { color: var(--soft); font-weight: 500; }
.glint th:first-child, .glint td:first-child { text-align: left; padding-left: 0; }
.glint td.best { font-weight: 700; }
.glint .looks { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 240px), 1fr));
  gap: 16px; }
.glint .looks img { display: block; width: 100%; border-radius: 4px; margin-bottom: 4px; }
.glint details { margin-top: 12px; } .glint summary { cursor: pointer; color: var(--soft); }
"""

# One crosshair a chart: it goes to the nearest place anything was measured, and reads out every line.
SCRIPT = """
for (const chart of document.querySelectorAll('.glint figure[data-lines]:not([data-on])')) {
  chart.dataset.on = 1;
  const {places, rows} = JSON.parse(chart.dataset.lines);
  const svg = chart.querySelector('svg'), cross = chart.querySelector('.cross'), tip = chart.querySelector('.tip');
  const hide = () => { cross.style.visibility = tip.style.visibility = 'hidden'; };
  const show = at => {
    const box = svg.getBoundingClientRect(), scale = box.width / svg.viewBox.baseVal.width;
    cross.setAttribute('x1', places[at].x); cross.setAttribute('x2', places[at].x);
    tip.replaceChildren();
    const head = document.createElement('span'); head.textContent = places[at].name; tip.append(head);
    for (const row of rows) {
      if (row.said[at] == null) continue;
      const line = document.createElement('div'), key = document.createElement('i');
      key.className = 'key'; key.style.background = row.color;
      const value = document.createElement('b'), name = document.createElement('span');
      value.textContent = row.said[at]; name.textContent = row.name;
      line.append(key, value, name); tip.append(line);
    }
    cross.style.visibility = tip.style.visibility = 'visible';
    const from = svg.offsetLeft ?? 0, x = places[at].x * scale;
    tip.style.top = (box.top - chart.getBoundingClientRect().top + 8) + 'px';
    tip.style.left = Math.max(0, x + 14 + tip.offsetWidth > box.width ? x - tip.offsetWidth - 14 : x + 14) + 'px';
  };
  let now = places.length - 1;
  svg.addEventListener('pointermove', event => {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) * svg.viewBox.baseVal.width / box.width;
    now = places.reduce((best, place, at) => Math.abs(place.x - x) < Math.abs(places[best].x - x) ? at : best, 0);
    show(now);
  });
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('focus', () => show(now));
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', event => {
    const by = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (by) { now = Math.min(places.length - 1, Math.max(0, now + by)); show(now); event.preventDefault(); }
  });
}
"""


def lasting(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 90 * 60 else f"{seconds / 3600:.1f} h"


def _number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def _ticks(low: float, high: float, about: int = 6) -> list[float]:
    """Round numbers from at or under `low` to at or over `high`."""
    rough = max(high - low, 1e-9) / about
    unit = 10.0 ** math.floor(math.log10(rough))
    step = next(unit * k for k in (1, 2, 2.5, 5, 10) if unit * k >= rough * 0.999)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [round(at * step, 10) for at in range(first, last + 1)]


def _lines(
    title: str,
    series: Sequence[dict[str, Any]],
    *,
    along: str,
    place: Callable[[float], str],
    say: Callable[[float], str],
    levels: Sequence[tuple[str, float]] = (),
    log: bool = False,
    even: Sequence[float] | None = None,
) -> str:
    """Lines over a shared axis. `series` have a `name`, a `color` and `points` of `(x, y)`.

    `levels` are what the lines are to be under, dashed. With `even`, those places are spaced alike.
    """
    places = sorted({x for one in series for x, _ in one["points"]})
    values = [y for one in series for _, y in one["points"]] + [y for _, y in levels]
    low, high = min(values), max(values)
    if log:
        ticks = [10.0**e * k for e in range(-4, 7) for k in (1, 3) if low / 3 < 10.0**e * k < high * 3.4]
        spot = math.log10
    else:
        ticks = _ticks(0.0 if low < 0.5 * high else low, high)
        spot = float
    bottom, top = spot(ticks[0]), spot(ticks[-1])
    first, last = places[0], places[-1]

    def px(x: float) -> float:
        share = places.index(x) / max(1, len(places) - 1) if even else (x - first) / max(1e-9, last - first)
        return LEFT + share * (W - LEFT - RIGHT)

    def py(y: float) -> float:
        return H - BOTTOM - (spot(y) - bottom) / (top - bottom) * (H - TOP - BOTTOM)

    drawn = []
    # As many decimals as the finest of them needs; on a log scale each has its own.
    digits = 0 if log else max(len(f"{tick:.6f}".rstrip("0").split(".")[1]) for tick in ticks)
    for tick in ticks:
        said = f"{tick:,.6g}" if log else f"{tick:,.{digits}f}"
        drawn.append(f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{py(tick):.1f}" y2="{py(tick):.1f}"/>')
        drawn.append(f'<text x="{LEFT - 8}" y="{py(tick) + 4:.1f}" text-anchor="end">{said}</text>')
    marks = places if even or len(places) < 3 else [t for t in _ticks(first, last, 5) if first <= t <= last]
    for mark in marks:
        x = px(mark) if even or len(places) < 3 else LEFT + (mark - first) / (last - first) * (W - LEFT - RIGHT)
        drawn.append(f'<text x="{x:.1f}" y="{H - BOTTOM + 18}" text-anchor="middle">{escape(place(mark))}</text>')
    drawn.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 4}" text-anchor="middle">{escape(along)}</text>')
    for name, level in levels:
        drawn.append(f'<line class="budget" x1="{LEFT}" x2="{W - RIGHT}" y1="{py(level):.1f}" y2="{py(level):.1f}"/>')
    ends: list[float] = []
    for one in series:
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in one["points"])
        drawn.append(
            f'<polyline points="{path}" fill="none" stroke="{one["color"]}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        x, y = one["points"][-1]
        drawn.append(
            f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="{one["color"]}" '
            'stroke="var(--surface)" stroke-width="2"/>'
        )
        if all(abs(py(y) - other) >= 14 for other in ends):  # Else the tooltip and the table have it.
            ends.append(py(y))
            drawn.append(f'<text class="value" x="{px(x) + 9:.1f}" y="{py(y) + 4:.1f}">{escape(say(y))}</text>')
    for name, level in levels:
        near = any(abs(py(level) - other) < 14 for other in ends)
        x, anchor, lift = (LEFT + 4, "start", -5) if near else (W - RIGHT + 6, "start", 4)
        drawn.append(f'<text x="{x}" y="{py(level) + lift:.1f}" text-anchor="{anchor}">{escape(name)}</text>')
    hover = {
        "places": [{"x": round(px(x), 1), "name": place(x)} for x in places],
        "rows": [
            {
                "name": one["name"],
                "color": one["color"],
                "said": [say(dict(one["points"])[x]) if x in dict(one["points"]) else None for x in places],
            }
            for one in series
        ]
        + [{"name": name, "color": "var(--soft)", "said": [say(level)] * len(places)} for name, level in levels],
    }
    legend = "".join(
        f'<span><i class="key" style="background:{one["color"]}"></i>{escape(one["name"])}</span>' for one in series
    )
    return (
        f'<figure data-lines="{escape(json.dumps(hover))}"><figcaption><span>{escape(title)}</span>'
        f'<span class="legend">{legend}</span></figcaption>'
        f'<svg viewBox="0 0 {W} {H}" role="img" tabindex="0" aria-label="{escape(title)}">{"".join(drawn)}'
        f'<line class="cross" y1="{TOP}" y2="{H - BOTTOM}"/></svg><div class="tip"></div></figure>'
    )


def _table(head: Sequence[str], rows: Sequence[Sequence[tuple[str, bool]]]) -> str:
    """`rows` of cells: what each says, and whether it is the best of its column."""
    top = "".join(f"<th>{escape(cell)}</th>" for cell in head)
    body = "".join(
        "<tr>" + "".join(f'<td{" class=best" if best else ""}>{escape(cell)}</td>' for cell, best in row) + "</tr>"
        for row in rows
    )
    return f'<div class="wide"><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


def colors(models: Sequence[str]) -> dict[str, str]:
    """Each model's own colour, which its half-precision twin shares."""
    said: dict[str, str] = {}
    for name in models:
        whole = name.removesuffix(" FP16")
        said.setdefault(whole, f"var(--s{len(said) + 1})" if len(said) < 8 else "var(--other)")
    return said | {name: said[name.removesuffix(" FP16")] for name in models}


def _engine(levels: list[float]) -> list[tuple[str, float]]:
    """The engine's own error as one level, where every model was scored on the same scenes."""
    return [("Engine", levels[0])] if max(levels) - min(levels) < 0.01 * levels[0] else []


def _curves(curves: dict[str, list[dict[str, float]]], by: dict[str, str]) -> str:
    curves = {name: points for name, points in curves.items() if points}
    if not curves:
        return ""
    charts = []
    for title, key in (
        ("Error on what is being taught (%)", "taught"),
        ("Error on scenes it never saw (%)", "held"),
    ):
        charts.append(
            _lines(
                title,
                [
                    {
                        "name": f"{name}, {lasting(points[-1]['sec'])}",
                        "color": by[name],
                        "points": [(p["step"], p[f"{key}_pct"]) for p in points],
                    }
                    for name, points in curves.items()
                ],
                along="Training steps",
                place=lambda step: f"{step:,.0f}",
                say=lambda pct: f"{pct:.2f}%",
                levels=_engine([points[-1][f"{key}_engine_pct"] for points in curves.values()]),
            )
        )
    rows = [
        [(cell, False) for cell in (name, f"{p['step']:,}", lasting(p["sec"]), *(
            f"{p[key]:.2f}%" for key in ("taught_pct", "taught_engine_pct", "held_pct", "held_engine_pct")
        ))]
        for name, points in curves.items()
        for p in points
    ]
    head = ("Model", "Step", "Trained for", "Taught", "Engine there", "Never seen", "Engine there")
    return (
        f'<div class="charts">{"".join(charts)}</div>'
        f"<details><summary>Every point</summary>{_table(head, rows)}</details>"
    )


def curves(trained: dict[str, list[dict[str, float]]]) -> str:
    """The training curves by themselves, for a notebook to draw again as they grow."""
    return (
        f'<style>{STYLE}</style><div class="glint">{_curves(trained, colors(list(trained)))}</div>'
        f"<script>{SCRIPT}</script>"
    )


def _say(metric: str, value: float) -> str:
    return _number(value, metrics.METRICS[metric]["digits"])


def _bars(title: str, rows: Sequence[tuple[str, float, str]], say: Callable[[float], str]) -> str:
    """`rows` of a name, a value and a colour."""
    most = max(value for _, value, _ in rows)
    body = "".join(
        f'<span>{escape(name)}</span><div><i style="width:{84 * value / most:.1f}%;background:{color}"></i>'
        f"{escape(say(value))}</div>"
        for name, value, color in rows
    )
    return f'<figure><figcaption>{escape(title)}</figcaption><div class="bars">{body}</div></figure>'


def _quality(rows: list[dict[str, Any]], by: dict[str, str]) -> str:
    made = []
    for name in dict.fromkeys(row["set"] for row in rows):
        here = [row for row in rows if row["set"] == name]
        judged = [metric for metric in metrics.METRICS if metric in here[0]]
        judge = metrics.METRICS["hdr_flip" if "hdr_flip" in judged else "err_pct"]["name"]
        best = {
            metric: (max if metrics.METRICS[metric]["up"] else min)(row[metric] for row in here if metric in row)
            for metric in judged
        }
        charts = [
            _bars(
                f"{metrics.METRICS[metric]['name']} {metrics.METRICS[metric]['unit']}".strip() + ", lower is better",
                [(row["method"], row[metric], by.get(row["method"], "var(--other)")) for row in here],
                lambda value, metric=metric: _say(metric, value),
            )
            for metric in ("err_pct", "hdr_flip")
            if metric in judged
        ]
        head = ["Picture"] + [
            f"{metrics.METRICS[m]['name']} {'↑' if metrics.METRICS[m]['up'] else '↓'}" for m in judged
        ]
        cells = [
            [(row["method"], False)]
            + [(_say(m, row[m]), row[m] == best[m]) if m in row else ("", False) for m in judged]
            + [(f"{row['better']} of {row['scenes']}" if row["method"] != "Engine" else "", False)]
            for row in here
        ]
        made.append(
            f"<h2>Picture quality: {escape(name)}, {here[0]['scenes']} scenes</h2>"
            f'<div class="charts">{"".join(charts)}</div><br>'
            f"{_table([*head, f'Beats the engine, {judge}'], cells)}"
        )
    return "".join(made)


def png(picture: np.ndarray) -> bytes:
    """An `[H, W, 3]` picture from 0 to 1 as a PNG file."""
    pixels = (np.clip(picture, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    height, width = pixels.shape[:2]

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    lines = b"".join(b"\0" + row.tobytes() for row in pixels)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(lines, 9))
        + chunk(b"IEND", b"")
    )


def _looks(looks: list[dict[str, Any]]) -> str:
    made = []
    for look in looks:
        target = look["pictures"]["Target"]
        scale = metrics.exposure(target)
        cells = []
        for name, picture in look["pictures"].items():
            shots = [metrics.shown(picture * scale)]
            if name != "Target" and metrics.have("flip_evaluator"):
                shots.append(metrics.flip(np.maximum(target, 0) * scale, np.maximum(picture, 0) * scale, hdr=True, seen=True))
            images = "".join(
                f'<img alt="{escape(name)}{", its error" if at else ""}" '
                f'src="data:image/png;base64,{base64.b64encode(png(shot)).decode()}">'
                for at, shot in enumerate(shots)
            )
            cells.append(f"<figure>{images}<span>{escape(name)}</span></figure>")
        made.append(
            f"<h2>What it looks like: {escape(look['set'])}</h2>"
            f"<p>{escape(look['scene'])}, the scene the engine does middling on. Under each picture is where "
            f"HDR-FLIP sees it differ from the target: the brighter, the more.</p>"
            f'<div class="looks">{"".join(cells)}</div>'
        )
    return "".join(made)


def _quickest(rows: list[dict[str, Any]], model: str) -> str:
    """Of a model's precisions, the one that is quicker on what it was measured on."""
    kinds = [name for name in (model, f"{model} FP16") if any(r["model"] == name for r in rows)]
    return min(kinds, key=lambda name: sum(r.get("p90_ms", math.inf) for r in rows if r["model"] == name))


def _headline(rows: list[dict[str, Any]]) -> str:
    """The resolution a single number is given for: 1080p, or else the last measured."""
    names = list(dict.fromkeys(row["resolution"] for row in rows))
    return "1080p" if "1080p" in names else names[-1]


def _speed(rows: list[dict[str, Any]], models: list[str], by: dict[str, str]) -> str:
    good = [row for row in rows if "p90_ms" in row and not row["footage"]]
    made = ["<h2>Speed</h2>"]
    pixels = {row["size"][0] * row["size"][1]: row["resolution"] for row in rows}
    shown = [(_quickest(rows, model), by[model]) for model in models] + [("OIDN", "var(--other)")]
    series = [
        {
            "name": name,
            "color": color,
            "points": sorted((r["size"][0] * r["size"][1], r["p90_ms"]) for r in good if r["model"] == name),
        }
        for name, color in shown
    ]
    series = [one for one in series if one["points"]]
    charts = []
    if series:
        charts.append(
            _lines(
                "Time for a frame, 90th percentile (ms, log scale)",
                series,
                along="Resolution",
                place=lambda count: pixels[int(count)],
                say=lambda ms: f"{ms:,.1f} ms" if ms < 100 else f"{ms:,.0f} ms",
                levels=FRAME_BUDGETS,
                log=True,
                even=sorted(pixels),
            )
        )
    at = _headline(rows)
    split = [
        (f"{name}{', over footage' if footage else ''}", row["stages_ms"])
        for name, _ in shown[:-1]
        for footage in (False, True)
        for row in rows
        if (row["model"], row["resolution"], row["footage"]) == (name, at, footage) and "stages_ms" in row
    ]
    if split:
        hues = dict(zip(STAGE_NAMES, ("var(--s3)", "var(--s4)", "var(--s5)", "var(--s7)")))
        legend = "".join(
            f'<span><i class="box" style="background:{hues[k]}"></i>{escape(v)}</span>' for k, v in STAGE_NAMES.items()
        )
        parts = "".join(
            f"<div><span>{escape(name)}, {sum(ms.values()):,.1f} ms</span>"
            '<div class="parts" role="img" aria-label="'
            + escape(", ".join(f"{STAGE_NAMES[k]} {ms[k]:,.2f} ms" for k in STAGE_NAMES))
            + '">'
            + "".join(
                f'<i title="{escape(STAGE_NAMES[k])}: {ms[k]:,.2f} ms, {100 * ms[k] / sum(ms.values()):.0f}%" '
                f'style="flex:{ms[k]:.4f};background:{hues[k]}"></i>'
                for k in STAGE_NAMES
                if ms[k] > 0
            )
            + "</div></div><br>"
            for name, ms in split
        )
        charts.append(
            f"<figure><figcaption><span>Where a frame's time goes at {escape(at)}</span></figcaption>"
            f'<div class="legend">{legend}</div><br>{parts}</figure>'
        )
    made.append(f'<div class="charts">{"".join(charts)}</div><br>')
    extra = [
        (key, name, digits)
        for key, name, digits in (
            ("vram_mb", "Memory, MB", 0), ("watts", "Watts", 0), ("joules", "Joules a frame", 2), ("busy_pct", "GPU busy, %", 0),
        )
        if any(key in row for row in rows)
    ]
    staged = [stage for stage in STAGE_NAMES if any("stages_ms" in row for row in rows)]
    head = ["Model", "Resolution", "Over", "p50 ms", "p90 ms", "p99 ms", "Frames a second", *(n for _, n, _ in extra)]
    cells = []
    for row in rows:
        cell = [row["model"], row["resolution"], "footage" if row["footage"] else "a drawn scene"]
        if "failed" in row:
            cell += [row["failed"]] + [""] * (len(head) - 4)
        else:
            cell += [_number(row[key]) for key in ("p50_ms", "p90_ms", "p99_ms", "fps")]
            cell += [_number(row[key], digits) if key in row else "" for key, _, digits in extra]
        cell += [_number(row["stages_ms"][s]) if "stages_ms" in row else "" for s in staged]
        cells.append([(one, False) for one in cell])
    made.append(_table([*head, *(f"{STAGE_NAMES[s]}, ms" for s in staged)], cells))
    made.append(
        "<p><br>One frame at a time, after a warm-up. A model's time is from the bytes Gauge sends to the bytes it "
        "gets back, the connection left out; OIDN's is from memory to memory of the same device.</p>"
    )
    return "".join(made)


def _tiles(said: dict[str, Any], models: list[str]) -> str:
    tiles = []
    rows = said["quality"]
    if rows:
        first = rows[0]["set"]
        by = "hdr_flip" if "hdr_flip" in rows[0] else "err_pct"
        here = [row for row in rows if row["set"] == first]
        engine = next(row for row in here if row["method"] == "Engine")
        best = min((row for row in here if row["model"]), key=lambda row: row[by])
        off = 100.0 * (best[by] / engine[by] - 1.0)
        tiles.append(
            (_say(by, best[by]), f"{metrics.METRICS[by]['name']} of {best['method']} on {first}",
             f"{abs(off):.0f}% {'less' if off < 0 else 'more'} than the engine's {_say(by, engine[by])}")
        )
    rows = said["speed"]
    if rows:
        at = _headline(rows)
        for model in models[:2]:
            name = _quickest(rows, model)
            row = next(
                (r for r in rows if (r["model"], r["resolution"], r["footage"]) == (name, at, False)), {}
            )
            if "p90_ms" in row:
                memory = f", {row['vram_mb']:,} MB" if "vram_mb" in row else ""
                tiles.append((f"{row['p90_ms']:,.1f} ms", f"{name}, a frame at {at}", f"{row['fps']:,.1f} a second{memory}"))
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><span>{escape(label)}</span><b>{escape(value)}</b><span>{escape(more)}</span></div>'
            for value, label, more in tiles
        )
        + "</div>"
        if tiles
        else ""
    )


def page(said: dict[str, Any], looks: list[dict[str, Any]]) -> str:
    """The whole of `glint.bench.bench` as one HTML file."""
    on = said["machine"]
    models = [size["model"] for size in said["sizes"]]
    by = colors([*models, *(f"{model} FP16" for model in models)])
    where = [
        on["device"],
        f"{on['vram_gb']} GB" if "vram_gb" in on else f"{on['threads']} threads",
        *(f"{name} {on[key]}" for key, name in (("driver", "driver"), ("cuda", "CUDA")) if on.get(key)),
        f"PyTorch {on['torch']}",
        *([f"commit {on['commit']}"] if on["commit"] else []),
        on["measured"],
    ]
    sizes = _table(
        ("Model", "Parameters", "FP16 size", "Work at 1080p, one evaluation"),
        [
            [(cell, False) for cell in (
                s["model"], f"{s['params']:,}", f"{s['fp16_mb']} MB", f"{s['gmacs_1080p']:,.0f} GMAC"
            )]
            for s in said["sizes"]
        ],
    )
    trained = _curves(said["curves"], by)
    packages = {"flip_evaluator": "FLIP", "pyoidn": "Open Image Denoise"}
    left = [packages[name] for name in said["left_out"]]
    note = (
        f"<p><br>Without {' and '.join(left)}: <code>pip install 'glint-posterior[bench]'</code></p>" if left else ""
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1"><title>GLINT bench</title>'
        "<style>:root { color-scheme: light dark; } body { margin: 0; background: light-dark(#ffffff, #191919); }"
        f'{STYLE}</style></head><body><main class="glint"><h1>GLINT bench</h1>'
        f"<p>{escape(' · '.join(where))}</p>{_tiles(said, models)}"
        + (f"<h2>Training</h2>{trained}" if trained else "")
        + (_quality(said["quality"], by) if said["quality"] else "")
        + _looks(looks)
        + (_speed(said["speed"], models, by) if said["speed"] else "")
        + f"<h2>Models</h2>{sizes}{note}</main><script>{SCRIPT}</script></body></html>"
    )
