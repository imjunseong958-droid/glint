"""Random rooms for `gauge posterior dataset` (`glint.rooms`)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import struct

import numpy as np
import pytest

from glint.rooms import _pattern, patterned_box, room_document, smoke_file, write_rooms
from glint.cli import cli_main


def test_a_seed_is_one_room_and_every_room_has_what_the_net_is_to_learn() -> None:
    rooms = [room_document(seed) for seed in range(60)]
    assert rooms == [room_document(seed) for seed in range(60)]
    assert len(set(rooms)) == len(rooms)
    for room in rooms:
        # Without it Gauge sends no indirect light, and there is nothing to learn about it.
        assert room.count("kind=bounce") == 1
        assert room.count("gen=camera@1") == 1
        assert "kind=point" in room or "kind=directional" in room
        clips = re.findall(r"clip (\S+) ", room)
        assert len(set(clips)) == len(clips)
    # Each kind of light Gauge sends is in some and not in others.
    for light in ("subsurface=", "metallic=1", "emissive=", "kind=sh ", "smoke.gvdb", ".glb"):
        assert 0 < sum(light in room for room in rooms) < len(rooms), light
    walled = ["clip ceiling" in room for room in rooms]
    assert any(walled) and not all(walled)
    assert all("clip ceiling" in room_document(seed, open_share=0.0) for seed in range(20))
    assert not any("clip ceiling" in room_document(seed, open_share=1.0) for seed in range(20))


def test_a_longer_room_moves_its_camera_and_the_command_writes_projects(tmp_path: Path) -> None:
    assert "x={0f:" not in room_document(3)
    longer = [room_document(seed, frames=8) for seed in range(40)]
    assert all(re.search(r"clip cam .*\n      set x=\{0f:\S+ 7f:\S+\} y=", room) for room in longer)
    # Lights that change and things that move are in some and not in others.
    for moves in (r"intensity=\{0f:", r"clip thing\d .*\n.* x=\{0f:"):
        assert 0 < sum(bool(re.search(moves, room)) for room in longer) < len(longer), moves
    # But for that it is the same room as one frame of it.
    first = re.sub(r"\{0f:(\S+) 7f:\S+\}", r"\1", longer[3]).replace("dur=8f", "dur=1f")
    assert first == room_document(3)

    assert cli_main(["make-rooms", "--out-dir", str(tmp_path), "--count", "3", "--seed", "5"]) == 0
    assert sorted(p.parent.name for p in tmp_path.rglob("project.gauge")) == [
        "room000005",
        "room000006",
        "room000007",
    ]
    assert write_rooms(tmp_path, 1, seed=5)[0].read_text() == room_document(5)


def test_a_pattern_is_on_a_box_of_the_size_it_stands_for(tmp_path: Path) -> None:
    for path in write_rooms(tmp_path, 12, seed=0):
        beside = {file.name for file in path.parent.glob("*.glb")}
        assert beside == set(re.findall(r'file="(\S+\.glb)"', path.read_text()))
    size = (0.3, 0.2, 0.5)
    picture = _pattern(random.Random(4))
    data = patterned_box(size, picture, 0.1)
    magic, version, length = struct.unpack_from("<4s2I", data)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    said_long, _ = struct.unpack_from("<I4s", data, 12)
    said = json.loads(data[20 : 20 + said_long])
    held = data[28 + said_long :]
    assert held[said["bufferViews"][4]["byteOffset"] :].startswith(picture)
    numbers = np.frombuffer(held, "<f4", 24 * 8)
    places, normals, uv = numbers[:72].reshape(-1, 3), numbers[72:144].reshape(-1, 3), numbers[144:]
    assert np.allclose(places.max(0), np.array(size) / 2) and np.allclose(places.min(0), -np.array(size) / 2)
    assert uv.max() == pytest.approx(5.0)
    # Every triangle turns the way its side looks, which is outward.
    corners = np.frombuffer(held, "<u2", 36, said["bufferViews"][3]["byteOffset"]).reshape(-1, 3)
    a, b, c = (places[corners[:, i]] for i in range(3))
    turned = np.cross(b - a, c - a)
    assert np.allclose(turned / np.linalg.norm(turned, axis=1, keepdims=True), normals[corners[:, 0]])
    assert ((a + b + c) * normals[corners[:, 0]]).sum(1).min() > 0


def test_smoke_is_written_beside_the_rooms_that_have_it(tmp_path: Path) -> None:
    for path in write_rooms(tmp_path, 30, seed=0):
        beside = path.parent / "smoke.gvdb"
        assert beside.exists() == ("smoke.gvdb" in path.read_text())
    deepest = []
    for seed in range(30):
        data = smoke_file(seed)
        assert data == smoke_file(seed)
        assert data.startswith(b"GVDB\0\0\0\x01")
        # One grid, its blocks of 8 voxels a side, and nothing after them.
        name = 16 + 7
        *_, across, _, _, background, blocks = struct.unpack_from("<4f3IfI", data, name)
        assert (across, background) == (24, 0.0) and 0 < blocks <= 27
        assert len(data) == name + 36 + blocks * (12 + 4 * 512)
        voxels = [
            value
            for block in range(blocks)
            for value in struct.unpack_from("<512f", data, name + 36 + block * 2060 + 12)
        ]
        assert min(voxels) == 0.0
        deepest.append(max(voxels))
    # From a haze to smoke no light gets straight through.
    assert min(deepest) < 2 and max(deepest) > 20
