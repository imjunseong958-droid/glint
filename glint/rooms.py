"""Gauge documents of random rooms, for `gauge posterior dataset` to make training files of.

What a room is lit by and what stands in it differ from one to the next: the colours and gloss of
the walls, boxes, balls and tubes on the floor, a lamp, sometimes light from all around, and where
the camera is. A share of them has no walls: things on open ground under a sun and a sky.

Between them they have every light Gauge sends a model, since a net does with a pass it never saw
whatever its untrained weights do: all have a light of `kind=bounce`, without which Gauge sends no
indirect light; some things are metal, some give off light, some are lit from inside (`subsurface`),
and some stand in smoke (a `.gvdb` file beside the document), thin to deep. Some boxes and walls
have a pattern on them (a `.glb` file each), so that a net learns to tell a surface from its light.

Over more frames than one the camera goes a little sideways, some things and lamps move, and some
lights brighten or dim, so that a net learns when what it remembers is still true.

The standard library alone is used, and the same seed writes the same files.
"""

from __future__ import annotations

from array import array
import colorsys
import json
import math
from pathlib import Path
import random
import struct
import sys
import zlib

FLOOR = 0.425  # Where things stand, in frame heights below the middle; y goes down.
GLOSS = (1, 1, 0.8, 0.5, 0.25)
PATTERNED = 0.35  # Of the boxes and walls.
SMOKE = "smoke.gvdb"
SMOKE_ACROSS = 24  # Voxels along each side of a puff, three of `.gvdb`'s blocks.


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
    """A puff of smoke as a `.gvdb` file: a ball a frame height wide, uneven, denser inward."""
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
    head = struct.pack("<8sII", b"GVDB\0\0\0\x01", 1, len(name)) + name
    grid = struct.pack("<4f3IfI", 1 / side, -0.5, -0.5, -0.5, side, side, side, 0.0, len(tiles))
    return head + grid + b"".join(tiles)


def _pattern(rng: random.Random, across: int = 64) -> bytes:
    """A picture that repeats, as a PNG: checks, stripes, spots or speckle, of two colours."""
    kind = rng.choice(("checks", "stripes", "spots", "speckle"))
    many = rng.choice((1, 2, 4))
    ink, ground = (bytes.fromhex(_color(rng, value=(0.03, 0.95))[1:]) for _ in range(2))

    def inked(x: int, y: int) -> bool:
        u, v = x * many / across % 1.0, y * many / across % 1.0
        if kind == "checks":
            return (u < 0.5) != (v < 0.5)
        if kind == "stripes":
            return u < 0.4
        if kind == "spots":
            return (u - 0.5) ** 2 + (v - 0.5) ** 2 < 0.09
        return rng.random() < 0.4

    rows = b"".join(
        b"\0" + b"".join(ink if inked(x, y) else ground for x in range(across)) for y in range(across)
    )

    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    head = struct.pack(">2I5B", across, across, 8, 2, 0, 0, 0)
    ends = (chunk(b"IHDR", head), chunk(b"IDAT", zlib.compress(rows, 9)), chunk(b"IEND", b""))
    return b"\x89PNG\r\n\x1a\n" + b"".join(ends)


def patterned_box(size: tuple[float, float, float], picture: bytes, tile: float) -> bytes:
    """A box as a `.glb` file, `picture` on each side of it once every `tile` frame heights."""
    places, normals, on_picture = (array("f") for _ in range(3))
    corners = array("H")
    for axis in range(3):
        for side in (-1.0, 1.0):
            # Three axes in this order turn the way the outside is seen to.
            a, b = (axis + 1) % 3, (axis + 2) % 3
            first = len(places) // 3
            for s, t in ((-side, -1.0), (side, -1.0), (side, 1.0), (-side, 1.0)):
                at, out = [0.0] * 3, [0.0] * 3
                at[axis], at[a], at[b] = side * size[axis] / 2, s * size[a] / 2, t * size[b] / 2
                out[axis] = side
                places.extend(at)
                normals.extend(out)
                on_picture.extend(((s + 1) * size[a] / 2 / tile, (t + 1) * size[b] / 2 / tile))
            corners.extend(first + corner for corner in (0, 1, 2, 0, 2, 3))
    if sys.byteorder == "big":
        for numbers in (places, normals, on_picture, corners):
            numbers.byteswap()
    parts = [places.tobytes(), normals.tobytes(), on_picture.tobytes(), corners.tobytes(), picture]
    views, data = [], b""
    for part in parts:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(part)})
        data += part + b"\0" * (-len(part) % 4)
    most = [side / 2 for side in size]
    kinds = ((5126, 24, "VEC3"), (5126, 24, "VEC3"), (5126, 24, "VEC2"), (5123, 36, "SCALAR"))
    numbers = [
        {"bufferView": view, "componentType": of, "count": count, "type": kind}
        for view, (of, count, kind) in enumerate(kinds)
    ]
    numbers[0] |= {"min": [-side for side in most], "max": most}
    attributes = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    said = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "accessors": numbers,
        "bufferViews": views,
        "buffers": [{"byteLength": len(data)}],
    }
    text = json.dumps(said).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data
    return struct.pack("<4s2I", b"glTF", 2, 12 + len(chunks)) + chunks


class _Scene:
    def __init__(self, seed: int, frames: int) -> None:
        self.rng = random.Random(seed)
        # What changes over the frames is drawn apart, so that a longer room is the same room.
        self.changes = random.Random(f"changes {seed}")
        self.frames = frames
        self.lines: list[str] = []
        # So are the patterns, and a room is the same room with them or without.
        self.patterns = random.Random(f"patterns {seed}")
        self.files: dict[str, bytes] = {}

    def shape(self, name: str, size: tuple[float, float, float], color: str) -> str:
        """A box of `color`, or now and then one with a pattern on it, which is a file."""
        width, height, length = size
        if self.patterns.random() >= PATTERNED:
            return f"kind=box width={width:.3f} height={height:.3f} length={length:.3f} color={color}"
        file = f"{name}.glb"
        tile = self.patterns.uniform(0.1, 0.5)
        self.files[file] = patterned_box(size, _pattern(self.patterns), tile)
        return f'file="{file}" height={height:.3f} unlit=false'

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
        made = self.shape(name, size, color)
        self.clip(name, "mesh", f"{made} roughness={self.rng.choice(GLOSS)} {at}")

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
            set_down = (
                f"x={along} y={FLOOR - height / 2:.3f} "
                f"z={self.rng.uniform(*z):.3f} rotate_y={self.rng.uniform(0, 90):.0f} "
                f"{_material(self.rng)}"
            )
            color, size = _color(self.rng), (width, height, length)
            made = f"kind={kind} width={width:.3f} height={height:.3f} length={length:.3f} color={color}"
            if kind == "box":
                made = self.shape(f"thing{i}", size, color)
            self.clip(f"thing{i}", "mesh", f"{made} {set_down}")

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
    return _room(seed, frames, size, open_share)[0]


def _room(
    seed: int, frames: int, size: tuple[int, int], open_share: float
) -> tuple[str, dict[str, bytes]]:
    """A document, and the files it asks for beside it."""
    scene = _Scene(int(seed), max(1, int(frames)))
    if scene.rng.random() < open_share:
        _open_ground(scene)
    else:
        _closed_room(scene)
    scene.clip("gi", "light", "kind=bounce")
    head = [
        "gauge 1",
        f'project name="room {int(seed)}"',
        f"sequence s1 rate=24 size={int(size[0])}x{int(size[1])} audio=48000",
    ]
    text = "\n".join(head + scene.lines) + "\n"
    if SMOKE in text:
        scene.files[SMOKE] = smoke_file(int(seed))
    return text, scene.files


def write_rooms(
    out_dir: str | Path,
    count: int,
    *,
    seed: int = 0,
    frames: int = 1,
    size: tuple[int, int] = (256, 144),
    open_share: float = 0.25,
) -> list[Path]:
    """Write `count` projects, `room<seed>/project.gauge` for each seed from `seed` up."""
    written = []
    for one in range(int(seed), int(seed) + int(count)):
        path = Path(out_dir) / f"room{one:06d}" / "project.gauge"
        path.parent.mkdir(parents=True, exist_ok=True)
        document, files = _room(one, frames, size, open_share)
        path.write_text(document, encoding="utf-8")
        for name, data in files.items():
            (path.parent / name).write_bytes(data)
        written.append(path)
    return written
