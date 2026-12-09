"""Turns Bob-omb Battlefield, read from your own copy of Super Mario 64, into a task file.

  python import_level.py ../godot/baserom.us.z64

Writes tasks/local/bob.json: the level's collision surfaces and a route from the start to
the top of the mountain. That folder is ignored by git, because the level belongs to
Nintendo: do not commit or share the file.
"""

import argparse
import hashlib
import heapq
import json
import math
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
US_SHA1 = "9bef1128717f958171a4afac3ed78ee2bb4e86ce"

# The level table of the US ROM: a level script that jumps by level number.
SCRIPTS_START, SCRIPTS_END = 0x2ABCA0, 0x2AC6B0
BOB = 9
# Level script commands.
EXECUTE, EXIT, JUMP_IF, LOAD_MIO0, AREA, OBJECT, MARIO_POS, TERRAIN = (
    0x00, 0x02, 0x0C, 0x18, 0x1F, 0x24, 0x2B, 0x2E)
# Surface types whose triangles carry one more value (a force or a direction).
WITH_FORCE = {0x0004, 0x000E, 0x0024, 0x0025, 0x0027, 0x002C, 0x002D}

# The route. A floor flatter than this can be walked without sliding.
WALKABLE_NORMAL = 0.8
VERY_SLIPPERY = 0x0014
# The floor is sampled every GRID units. Between samples Mario can climb STEEPEST units
# per unit walked, plus a STEP, unless a wall is in the way at the height of his chest.
GRID = 100
STEEPEST, STEP, CHEST = 0.8, 30, 80
# A gap this wide can be jumped over, onto a floor that is not much higher.
JUMP_REACH, JUMP_UP, JUMP_DOWN = 4, 100, 200
WAYPOINT_SPACING = 500.0
# Half of Mario's width.
BODY = 60


def commands(data, start):
    """Level script commands from `start` on, as (type, bytes)."""
    offset = start
    while offset + 4 <= len(data):
        kind, size = data[offset] & 0x3F, data[offset + 1]
        if size < 4:
            return
        yield kind, data[offset:offset + size]
        if kind == EXIT:
            return
        offset += size


def unpack_mio0(data):
    if data[:4] != b"MIO0":
        raise ValueError("not a MIO0 block")
    size, packed, raw = struct.unpack(">III", data[4:16])
    out = bytearray()
    bit = 0
    while len(out) < size:
        if data[16 + bit // 8] & (0x80 >> (bit % 8)):
            out.append(data[raw])
            raw += 1
        else:
            value = struct.unpack_from(">H", data, packed)[0]
            packed += 2
            start = len(out) - (value & 0x0FFF) - 1
            for i in range((value >> 12) + 3):
                out.append(out[start + i])
        bit += 1
    return bytes(out)


def level_script(rom):
    table = rom[SCRIPTS_START:SCRIPTS_END]
    for offset in range(0, len(table) - 12, 4):
        if table[offset] != JUMP_IF or table[offset + 1] != 12:
            continue
        value, target = struct.unpack_from(">II", table, offset + 4)
        if value != BOB:
            continue
        target &= 0xFFFFFF
        if table[target] != EXECUTE:
            continue
        start, end, entry = struct.unpack_from(">III", table, target + 4)
        return rom[start:end], entry & 0xFFFFFF
    raise ValueError("Bob-omb Battlefield is not where the US ROM has it")


def read_level(rom):
    script, entry = level_script(rom)
    segments = {}
    area = None
    spawn = terrain = None
    objects = []
    for kind, command in commands(script, entry):
        if kind == LOAD_MIO0:
            number = command[3]
            start, end = struct.unpack_from(">II", command, 4)
            segments[number] = unpack_mio0(rom[start:end])
        elif kind == AREA:
            area = command[2]
        elif kind == MARIO_POS:
            spawn = struct.unpack_from(">hhh", command, 6)
        elif kind == TERRAIN and area == 1:
            pointer = struct.unpack_from(">I", command, 4)[0]
            terrain = (pointer >> 24, pointer & 0xFFFFFF)
        elif kind == OBJECT and area == 1:
            objects.append(struct.unpack_from(">hhh", command, 4))
    if spawn is None or terrain is None:
        raise ValueError("the level script has no start or no terrain")
    return read_collision(segments[terrain[0]], terrain[1]), list(spawn), objects


def read_collision(data, offset):
    def take(count, signed=True):
        nonlocal offset
        values = struct.unpack_from(f">{count}{'h' if signed else 'H'}", data, offset)
        offset += 2 * count
        return values

    if take(1)[0] != 0x0040:
        raise ValueError("not collision data")
    vertices = [take(3) for _ in range(take(1)[0])]
    triangles, types = [], []
    while True:
        kind = take(1, signed=False)[0]
        if kind == 0x0041:
            return vertices, triangles, types
        for _ in range(take(1)[0]):
            triangles.append(take(3))
            types.append(kind)
            if kind in WITH_FORCE:
                take(1)


def normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    length = math.sqrt(sum(x * x for x in n))
    return tuple(x / length for x in n) if length else (0.0, 0.0, 0.0)


def floor_samples(vertices, triangles, types):
    """The walkable floors under each point of a horizontal grid: {(i, k): [heights]}."""
    cells = {}
    for triangle, kind in zip(triangles, types):
        a, b, c = (vertices[i] for i in triangle)
        up = normal(a, b, c)[1]
        if up < WALKABLE_NORMAL or (kind == VERY_SLIPPERY and up < 0.97):
            continue
        area = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2])
        if area == 0:
            continue
        for i in range(math.ceil(min(a[0], b[0], c[0]) / GRID), max(a[0], b[0], c[0]) // GRID + 1):
            for k in range(math.ceil(min(a[2], b[2], c[2]) / GRID), max(a[2], b[2], c[2]) // GRID + 1):
                x, z = i * GRID, k * GRID
                u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / area
                v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / area
                if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
                    continue
                height = u * a[1] + v * b[1] + (1 - u - v) * c[1]
                heights = cells.setdefault((i, k), [])
                if all(abs(height - other) > 1 for other in heights):
                    heights.append(height)
    return cells


def wall_cells(vertices, triangles):
    """The walls near each grid point."""
    cells = {}
    for triangle in triangles:
        a, b, c = (vertices[i] for i in triangle)
        if abs(normal(a, b, c)[1]) > 0.01:
            continue
        for i in range(min(a[0], b[0], c[0]) // GRID - 1, max(a[0], b[0], c[0]) // GRID + 2):
            for k in range(min(a[2], b[2], c[2]) // GRID - 1, max(a[2], b[2], c[2]) // GRID + 2):
                cells.setdefault((i, k), []).append((a, b, c))
    return cells


def crosses(p, q, triangle):
    """Whether the segment from p to q goes through the triangle."""
    a, b, c = triangle
    direction = [q[i] - p[i] for i in range(3)]
    e1 = [b[i] - a[i] for i in range(3)]
    e2 = [c[i] - a[i] for i in range(3)]

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    h = cross(direction, e2)
    det = dot(e1, h)
    if abs(det) < 1e-9:
        return False
    s = [p[i] - a[i] for i in range(3)]
    u = dot(s, h) / det
    r = cross(s, e1)
    v = dot(direction, r) / det
    along = dot(e2, r) / det
    return u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9 and 0 <= along <= 1


def walkable_graph(vertices, triangles, types):
    """Floor points of the grid, linked to the neighbors Mario can walk to."""
    floors = floor_samples(vertices, triangles, types)
    walls = wall_cells(vertices, triangles)
    points, ids = [], {}
    for (i, k), heights in floors.items():
        ids[(i, k)] = []
        for height in heights:
            ids[(i, k)].append(len(points))
            points.append((i * GRID, height, k * GRID))
    links = [[] for _ in points]
    steps = [(di, dk) for di in (-1, 0, 1) for dk in (-1, 0, 1) if di or dk]
    for (i, k), here in ids.items():
        for a in here:
            p = points[a]
            for di, dk in steps:
                for b in ids.get((i + di, k + dk), []):
                    q = points[b]
                    if abs(q[1] - p[1]) > math.hypot(di, dk) * GRID * STEEPEST + STEP:
                        continue
                    low, high = (p[0], p[1] + CHEST, p[2]), (q[0], q[1] + CHEST, q[2])
                    if any(crosses(low, high, wall) for wall in walls.get((i, k), [])):
                        continue
                    links[a].append(b)
    # Walking along a drop costs more, which keeps the route in the middle of the paths.
    edge = {a for a in range(len(points)) if len(links[a]) < 8}
    near = edge | {a for a in range(len(points)) if any(b in edge for b in links[a])}
    for a in range(len(points)):
        links[a] = [(b, math.dist(points[a], points[b]) * (4 if b in edge else 2 if b in near else 1))
                    for b in links[a]]
    # Jumps cost much more than walking, so the route takes them only where it must.
    for (i, k), here in ids.items():
        for a in here:
            if a not in edge:
                continue
            p = points[a]
            for di in range(-JUMP_REACH, JUMP_REACH + 1):
                for dk in range(-JUMP_REACH, JUMP_REACH + 1):
                    if not 1 < math.hypot(di, dk) <= JUMP_REACH:
                        continue
                    for b in ids.get((i + di, k + dk), []):
                        q = points[b]
                        if b not in edge or not -JUMP_DOWN <= q[1] - p[1] <= JUMP_UP:
                            continue
                        low, high = (p[0], p[1] + CHEST, p[2]), (q[0], q[1] + CHEST, q[2])
                        near_walls = {wall for step in range(3) for wall in
                                      walls.get((i + round(di * step / 2), k + round(dk * step / 2)), [])}
                        if not any(crosses(low, high, wall) for wall in near_walls):
                            links[a].append((b, 10 * math.dist(p, q)))
    return points, links


def reachable(links, start):
    """Cheapest costs from `start`, and the node each one is reached from."""
    distance, previous = {start: 0.0}, {}
    queue = [(0.0, start)]
    while queue:
        d, here = heapq.heappop(queue)
        if d > distance[here]:
            continue
        for there, cost in links[here]:
            if d + cost < distance.get(there, math.inf):
                distance[there] = d + cost
                previous[there] = here
                heapq.heappush(queue, (d + cost, there))
    return distance, previous


def find_route(vertices, triangles, types, spawn, goal):
    """The walk, with as few jumps as possible, from the start to the goal."""
    points, links = walkable_graph(vertices, triangles, types)
    start = min(range(len(points)), key=lambda i: math.dist(points[i], spawn))
    distance, previous = reachable(links, start)
    top = min(distance, key=lambda i: math.dist(points[i], goal))
    if math.dist(points[top], goal) > 2 * GRID:
        raise ValueError(f"no route to the goal: the closest floor reached is {points[top]}")
    route = [top]
    while route[-1] != start:
        route.append(previous[route[-1]])
    route = [points[i] for i in reversed(route)]
    return route, sum(math.dist(a, b) for a, b in zip(route, route[1:]))


def straight_path(vertices, triangles, types):
    """Returns a test of whether Mario can walk from a to b in a straight line."""
    floors = floor_samples(vertices, triangles, types)
    walls = wall_cells(vertices, triangles)

    def clear(a, b):
        run = math.hypot(b[0] - a[0], b[2] - a[2])
        if run == 0:
            return True
        # Mario is not a point: look along both of his sides too.
        sideways = ((b[2] - a[2]) / run * BODY, (a[0] - b[0]) / run * BODY)
        steps = max(1, math.ceil(run / (GRID / 2)))
        for side in (-1, 0, 1):
            previous = None
            for step in range(steps + 1):
                x, y, z = (a[i] + (b[i] - a[i]) * step / steps for i in range(3))
                x, z = x + side * sideways[0], z + side * sideways[1]
                cell = (round(x / GRID), round(z / GRID))
                if side == 0 and all(abs(height - y) > GRID for height in floors.get(cell, [])):
                    return False
                point = (x, y + CHEST, z)
                if previous and any(crosses(previous, point, wall) for wall in walls.get(cell, [])):
                    return False
                previous = point
        return True

    return clear


def space_waypoints(route, spacing, clear=lambda a, b: True):
    """Points along the route, each in a straight line from the one before where possible.

    The reward leads Mario straight to the next waypoint, so there must be one before
    every wall or drop that the route goes around.
    """
    minimum = spacing / 2
    waypoints, last = [], route[0]
    for previous, point in zip(route, route[1:]):
        if (math.dist(last, point) > spacing or not clear(last, point)) and math.dist(last, previous) >= minimum:
            waypoints.append(previous)
            last = previous
    if not waypoints or math.dist(waypoints[-1], route[-1]) >= minimum:
        waypoints.append(route[-1])
    else:
        waypoints[-1] = route[-1]
    return waypoints


def make_task(rom):
    (vertices, triangles, types), spawn, objects = read_level(rom)
    # The highest object the level places is King Bob-omb, at the top of the mountain.
    summit = max(objects, key=lambda position: position[1])
    route, length = find_route(vertices, triangles, types, spawn, summit)
    waypoints = space_waypoints(route, WAYPOINT_SPACING, straight_path(vertices, triangles, types))
    lowest = min(v[1] for v in vertices)
    task = {
        "name": "bob",
        "agents": 8,
        "ticks_per_decision": 4,
        "max_decisions": 1200,
        "spawn": spawn,
        "waypoint_radius": 220,
        "fall_below": lowest - 500,
        "death_floor": lowest - 3000,
        "rewards": {"progress": 0.01, "step": 0.0, "waypoint": 1.0, "goal": 10.0, "fall": 0.0},
        "waypoints": [{"p": [round(x) for x in point]} for point in waypoints],
        "vertices": [x for vertex in vertices for x in vertex],
        "triangles": [i for triangle in triangles for i in triangle],
        "surfaces": types,
    }
    return task, length


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rom", type=pathlib.Path, help="Your baserom.us.z64")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "tasks" / "local" / "bob.json")
    args = parser.parse_args()
    rom = args.rom.read_bytes()
    if hashlib.sha1(rom).hexdigest() != US_SHA1:
        sys.exit(f"{args.rom} is not the US version of Super Mario 64 in .z64 format")
    task, length = make_task(rom)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(task) + "\n", encoding="utf-8")
    print(f"{args.out}: {len(task['surfaces'])} triangles, {len(task['waypoints'])} waypoints, "
          f"route of {length:.0f} units from {task['spawn']} to {task['waypoints'][-1]['p']}")


if __name__ == "__main__":
    main()
