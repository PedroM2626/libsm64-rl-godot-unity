"""The level importer, on made-up data: no ROM needed."""

import pathlib
import struct
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "comparison"))
import import_level  # noqa: E402


def test_unpack_mio0():
    # "abcabcabc": three literals, then six bytes copied from three bytes back.
    block = b"MIO0" + struct.pack(">III", 9, 20, 22) + bytes([0b11100000, 0, 0, 0])
    block += struct.pack(">H", (6 - 3) << 12 | (3 - 1)) + b"abc"
    assert import_level.unpack_mio0(block) == b"abcabcabc"
    with pytest.raises(ValueError):
        import_level.unpack_mio0(b"nope" + bytes(12))


def test_read_collision():
    def words(*values):
        return struct.pack(f">{len(values)}h", *values)

    data = words(0x40, 3, 0, 0, 0, 100, 0, 0, 0, 0, 100)
    data += words(0, 1, 0, 2, 1)  # one triangle of the default type
    data += words(0x24, 1, 0, 2, 1, 5)  # one with a force
    data += words(0x41, 0x42)
    vertices, triangles, types = import_level.read_collision(data, 0)
    assert vertices == [(0, 0, 0), (100, 0, 0), (0, 0, 100)]
    assert triangles == [(0, 2, 1), (0, 2, 1)] and types == [0, 0x24]


class Level:
    def __init__(self):
        self.vertices, self.triangles = [], []

    def quad(self, a, b, c, d):
        first = len(self.vertices)
        self.vertices += [a, b, c, d]
        self.triangles += [(first, first + 1, first + 2), (first, first + 2, first + 3)]

    def floor(self, x0, x1, z0, z1, y=0):
        self.quad((x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0))

    def route(self, spawn, goal):
        types = [0] * len(self.triangles)
        return import_level.find_route(self.vertices, self.triangles, types, spawn, goal)


def test_route_goes_around_a_wall():
    level = Level()
    level.floor(0, 2000, 0, 2000)
    level.quad((1000, 0, 0), (1000, 500, 0), (1000, 500, 1500), (1000, 0, 1500))
    route, length = level.route((200, 0, 200), (1800, 0, 200))
    assert route[0] == (200, 0, 200) and route[-1] == (1800, 0, 200)
    assert max(point[2] for point in route) > 1500
    assert length > 3000


def test_route_jumps_over_a_gap_it_cannot_walk_around():
    level = Level()
    level.floor(0, 1000, 0, 600)
    level.floor(1300, 2300, 0, 600)
    route, _ = level.route((200, 0, 300), (2000, 0, 300))
    assert max(abs(b[0] - a[0]) for a, b in zip(route, route[1:])) >= 300


def test_no_route_over_a_wide_gap():
    level = Level()
    level.floor(0, 1000, 0, 600)
    level.floor(2000, 3000, 0, 600)
    with pytest.raises(ValueError):
        level.route((200, 0, 300), (2500, 0, 300))


def test_waypoints_are_spaced_and_end_at_the_goal():
    route = [(x, 0, 0) for x in range(0, 2201, 100)]
    assert import_level.space_waypoints(route, 600) == [(600, 0, 0), (1200, 0, 0), (1800, 0, 0), (2200, 0, 0)]
    assert import_level.space_waypoints(route[:-2], 600)[-1] == (2000, 0, 0)
