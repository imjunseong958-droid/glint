"""Kerf documents of random rooms, for `kerf posterior dataset` to make training files of.

What a room is lit by and what stands in it differ from one to the next: the colours and gloss of
the walls, boxes, balls and tubes on the floor, a lamp, sometimes light from all around, and where
the camera is. A share of them has no walls: things on open ground under a sun and a sky.

Between them they have every light Kerf sends a model, since a net does with a pass it never saw
whatever its untrained weights do: all have a light of `kind=bounce`, without which Kerf sends no
indirect light; some things are metal, some give off light, some are lit from inside (`subsurface`),
and some stand in smoke (a `.kvdb` file beside the document), thin to deep.

Over more frames than one the camera goes a little sideways, some things and lamps move, and some
lights brighten or dim, so that a net learns when what it remembers is still true.

The standard library alone is used, and the same seed writes the same files.
"""

from __future__ import annotations

from array import array
import colorsys
import math
from pathlib import Path
import random
import struct
import sys

FLOOR = 0.425  # Where things stand, in frame heights below the middle; y goes down.
GLOSS = (1, 1, 0.8, 0.5, 0.25)
SMOKE = "smoke.kvdb"
SMOKE_ACROSS = 24  # Voxels along each side of a puff, three of `.kvdb`'s blocks.


def _color(
    rng: random.Random,
    saturation: tuple[float, float] = (0.0, 0.85),
    value: tuple[float, float] = (0.35, 0.95),
) -> str:
    rgb = colorsys.hsv_to_rgb(rng.random(), rng.uniform(*saturation), rng.uniform(*value))
    return "#" + "".join(f"{int(255 * channel):02x}" for channel in rgb)


def _material(rng: random.Random) -> str:
    """What a thing is made of: mostly plain, else metal, lit from inside or giving off light."""
    kind = rng.random()
    if kind < 0.12:
        return f"metallic=1 roughness={rng.uniform(0.2, 0.6):.2f}"
    if kind < 0.27:
        inside = _color(rng, (0.3, 0.9), (0.7, 1.0))
        return (
            f"roughness={rng.uniform(0.4, 1):.2f} subsurface={rng.uniform(0.01, 0.1):.3f} "
            f"subsurface_color={inside}"
        )
    if kind < 0.35:
        return f"roughness=1 emissive={rng.uniform(0.4, 3):.2f}"
    return f"roughness={rng.choice(GLOSS)}"


def _sky(rng: random.Random) -> str:
    """Light from all around: the same from everywhere, or brighter from above and from one side."""
    if rng.random() < 0.5:
        return (
            f"kind=ambient intensity={rng.uniform(0.15, 0.5):.2f} "
            f"color={_color(rng, (0.0, 0.3), (0.8, 1.0))}"
        )
    # Second-order SH, nine numbers a channel; the second to fourth lean along y (down), z and x.
    side = [rng.uniform(-0.3, 0.3) for _ in range(2)]
    numbers = []
    for _ in range(3):
        level = rng.uniform(0.2, 0.5)
        lean = [-rng.uniform(0.1, 0.5), *side]
        numbers += [level, *(level * by for by in lean), *(0.0 for _ in range(5))]
    return 'kind=sh sh_coeffs="' + " ".join(f"{number:.3f}" for number in numbers) + '"'


def smoke_file(seed: int) -> bytes:
    """A puff of smoke as a `.kvdb` file: a ball a frame height wide, uneven, denser inward."""
    rng = random.Random(f"smoke {seed}")
    side, blocks = SMOKE_ACROSS, SMOKE_ACROSS // 8
    # From a haze to white smoke no light gets straight through.
    deepest = math.exp(rng.uniform(math.log(0.5), math.log(60.0)))
    waves = [
        ([rng.uniform(-9, 9) for _ in range(3)], rng.uniform(0, 6.3), rng.uniform(0.1, 0.3))
        for _ in range(4)
    ]

    def density(x: float, y: float, z: float) -> float:
        lumps = sum(
            strength * math.sin(way[0] * x + way[1] * y + way[2] * z + phase)
            for way, phase, strength in waves
        )
        return deepest * max(0.0, 1.0 - 4.0 * (x * x + y * y + z * z) + lumps * 0.6)

    tiles = []
    for block in range(blocks**3):
        corner = (block % blocks, block // blocks % blocks, block // blocks**2)
        tile = array("f")
        for voxel in range(512):
            inside = (voxel % 8, voxel // 8 % 8, voxel // 64)
            tile.append(density(*((8 * b + v + 0.5) / side - 0.5 for b, v in zip(corner, inside))))
        if max(tile) > 1e-3:
            if sys.byteorder == "big":
                tile.byteswap()
            tiles.append(struct.pack("<3i", *corner) + tile.tobytes())
    name = b"density"
    head = struct.pack("<8sII", b"KVDB\0\0\0\x01", 1, len(name)) + name
    grid = struct.pack("<4f3IfI", 1 / side, -0.5, -0.5, -0.5, side, side, side, 0.0, len(tiles))
    return head + grid + b"".join(tiles)


class _Scene:
    def __init__(self, seed: int, frames: int) -> None:
        self.rng = random.Random(seed)
        # What changes over the frames is drawn apart, so that a longer room is the same room.
        self.changes = random.Random(f"changes {seed}")
        self.frames = frames
        self.lines: list[str] = []

    def clip(self, name: str, fx: str, settings: str) -> None:
        self.lines += [
            f"  track T{name} video",
            f"    clip {name} gen={fx}@1 at=0f dur={self.frames}f",
            f"      set {settings}",
        ]

    def over(self, share: float, start: float, end: float) -> str:
        """A number that goes from `start` to `end` over the frames in `share` of the times."""
        if self.frames > 1 and self.changes.random() < share:
            return f"{{0f:{start:.3f} {self.frames - 1}f:{end:.3f}}}"
        return f"{start:.3f}"

    def box(self, name: str, size: tuple[float, float, float], at: str, color: str) -> None:
        width, height, length = size
        self.clip(
            name,
            "mesh",
            f"kind=box roughness={self.rng.choice(GLOSS)} width={width:.3f} height={height:.3f} "
            f"length={length:.3f} {at} color={color}",
        )

    def things(
        self, count: int, sides: tuple[float, float], x: float, z: tuple[float, float]
    ) -> None:
        for i in range(count):
            width, height, length = (self.rng.uniform(*sides) for _ in range(3))
            kind = self.rng.choice(("box", "sphere", "tube"))
            if kind == "sphere":
                height = length = width
            left = self.rng.uniform(-x, x)
            along = self.over(0.3, left, left + self.changes.uniform(-0.02, 0.02) * self.frames)
            self.clip(
                f"thing{i}",
                "mesh",
                f"kind={kind} width={width:.3f} height={height:.3f} length={length:.3f} "
                f"x={along} y={FLOOR - height / 2:.3f} "
                f"z={self.rng.uniform(*z):.3f} rotate_y={self.rng.uniform(0, 90):.0f} "
                f"{_material(self.rng)} color={_color(self.rng)}",
            )

    def light(self, low: float, high: float) -> str:
        """How strong a light is, sometimes brightening or dimming: what is remembered grows old."""
        return self.over(0.4, self.rng.uniform(low, high), self.changes.uniform(0.1, high))

    def smoke(self, share: float, x: float, z: tuple[float, float]) -> None:
        if self.rng.random() < share:
            self.clip(
                "smoke",
                "mesh",
                f'file="{SMOKE}" height={self.rng.uniform(0.25, 0.6):.3f} '
                f"x={self.rng.uniform(-x, x):.3f} y={self.rng.uniform(-0.1, 0.25):.3f} "
                f"z={self.rng.uniform(*z):.3f}",
            )

    def camera(self, x: float, y: tuple[float, float], pan: float) -> None:
        """A camera that goes a little sideways over the frames, so that what is hidden changes."""
        start = self.rng.uniform(-x, x)
        last = self.frames - 1
        along = f"{start:.3f}"
        if last > 0:
            along = f"{{0f:{start:.3f} {last}f:{start + self.changes.uniform(-0.02, 0.02) * last:.3f}}}"
        self.clip(
            "cam",
            "camera",
            f"x={along} y={self.rng.uniform(*y):.3f} pan={self.rng.uniform(-pan, pan):.1f}",
        )


def _closed_room(scene: _Scene) -> None:
    rng = scene.rng
    half, deep = rng.uniform(0.32, 0.55), rng.uniform(0.9, 1.5)
    wide = 2 * half + 0.6
    scene.box("floor", (wide, 0.05, deep), "y=0.45", _color(rng, (0.0, 0.6)))
    scene.box("ceiling", (wide, 0.05, deep), "y=-0.45", _color(rng, (0.0, 0.15), (0.7, 0.95)))
    scene.box("back", (wide, 0.95, 0.05), f"z={deep / 2:.3f}", _color(rng))
    scene.box("left", (0.05, 0.95, deep), f"x={-half:.3f}", _color(rng))
    scene.box("right", (0.05, 0.95, deep), f"x={half:.3f}", _color(rng))
    scene.things(rng.randint(1, 4), (0.1, 0.28), half - 0.18, (-0.15, deep / 2 - 0.25))
    across = [scene.changes.uniform(0.1 - half, half - 0.1), rng.uniform(0.1 - half, half - 0.1)]
    scene.clip(
        "lamp",
        "light",
        f"kind=point x={scene.over(0.3, across[1], across[0])} y={rng.uniform(-0.38, -0.1):.3f} "
        f"z={rng.uniform(-0.2, deep / 2 - 0.2):.3f} shadow=1 size={rng.choice((0.02, 0.1, 0.2))} "
        f"intensity={scene.light(0.5, 1.8)} color={_color(rng, (0.0, 0.35), (0.85, 1.0))}",
    )
    if rng.random() < 0.4:
        scene.clip("sky", "light", f"kind=ambient intensity={rng.uniform(0.05, 0.35):.2f}")
    scene.smoke(0.2, half - 0.2, (0.0, deep / 2 - 0.3))
    scene.camera(0.08, (-0.08, 0.08), 5.0)


def _open_ground(scene: _Scene) -> None:
    rng = scene.rng
    scene.box("ground", (5.0, 0.05, 4.0), "y=0.45 z=1", _color(rng, (0.0, 0.6)))
    scene.things(rng.randint(3, 7), (0.1, 0.45), 0.7, (-0.1, 1.2))
    scene.clip(
        "sun",
        "light",
        f"kind=directional x={rng.uniform(-1, 1):.2f} y={rng.uniform(0.4, 1):.2f} "
        f"z={rng.uniform(-0.8, 0.4):.2f} shadow=1 size={rng.choice((0, 1, 4))} "
        f"intensity={scene.light(0.6, 1.6)} color={_color(rng, (0.0, 0.25), (0.9, 1.0))}",
    )
    scene.clip("sky", "light", _sky(rng))
    scene.smoke(0.2, 0.5, (0.0, 1.0))
    scene.camera(0.15, (-0.2, 0.05), 8.0)


def room_document(
    seed: int, *, frames: int = 1, size: tuple[int, int] = (256, 144), open_share: float = 0.25
) -> str:
    """The text of one document, `frames` frames long; with a chance of `open_share`, without walls."""
    scene = _Scene(int(seed), max(1, int(frames)))
    if scene.rng.random() < open_share:
        _open_ground(scene)
    else:
        _closed_room(scene)
    scene.clip("gi", "light", "kind=bounce")
    head = [
        "kerf 1",
        f'project name="room {int(seed)}"',
        f"sequence s1 rate=24 size={int(size[0])}x{int(size[1])} audio=48000",
    ]
    return "\n".join(head + scene.lines) + "\n"


def write_rooms(
    out_dir: str | Path,
    count: int,
    *,
    seed: int = 0,
    frames: int = 1,
    size: tuple[int, int] = (256, 144),
    open_share: float = 0.25,
) -> list[Path]:
    """Write `count` projects, `room<seed>/project.kerf` for each seed from `seed` up."""
    written = []
    for one in range(int(seed), int(seed) + int(count)):
        path = Path(out_dir) / f"room{one:06d}" / "project.kerf"
        path.parent.mkdir(parents=True, exist_ok=True)
        document = room_document(one, frames=frames, size=size, open_share=open_share)
        path.write_text(document, encoding="utf-8")
        if SMOKE in document:
            (path.parent / SMOKE).write_bytes(smoke_file(one))
        written.append(path)
    return written
