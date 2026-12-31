"""Turns a Godot or Unity scene into a task file that every engine can play.

  # what is in the scene
  python comparison/export_level.py godot --exe <godot> --scene res://rl_parkour/parkour_env.tscn --list
  # the task: where Mario starts and what he must reach, by the names of objects of the scene
  python comparison/export_level.py unity --exe <Unity.exe> --scene Assets/ParkourRL/Scenes/CompetitiveParkour.unity \\
      --spawn SpawnPoint --waypoints Goal --route --out comparison/tasks/local/competitive.json

The level is what the scene gives libsm64: the nodes of the group libsm64_static_surfaces in
Godot and the objects with SM64StaticTerrain in Unity. Planets are the nodes with level_planet.gd
and the objects with LevelPlanet. Close the Unity Editor first.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from import_level import WAYPOINT_SPACING, find_route, space_waypoints, straight_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REWARDS = {"progress": 0.01, "step": 0.0, "waypoint": 1.0, "goal": 10.0, "fall": 0.0}
# How far below the course Mario is lost, and where the floor under everything goes.
FALL = 300
DEATH_FLOOR = 1700
# How high above Mario the engines sample the ground.
PROBE_HEIGHT = 200
# Height of a floor that is not there, as in tasks/galaxy.json.
NOWHERE = -1000000
SHAPES = ("sphere", "box", "torus", "hollow")
MIXED = "the engines do not support other surfaces next to planets"
UNITY_ERRORS = ("[LevelExporter]", "[LevelImporter]", "error CS", "another Unity instance", "license", "Exception")


def run_engine(engine, exe, script, method, arguments, worked, doing, timeout=900):
    """Runs a script of godot/level_tools, or the method of Unity that does the same."""
    exe = str(Path(shutil.which(exe) or exe).resolve())
    # A helper that Unity leaves running can keep its log open for a while.
    with tempfile.TemporaryDirectory(prefix="level_", ignore_cleanup_errors=True) as folder:
        log = Path(folder) / "log.txt"
        if engine == "godot":
            command = [exe, "--headless", "--path", str(ROOT / "godot"), "--script",
                       str(ROOT / "godot" / "level_tools" / script), "--", *arguments]
        else:
            command = [exe, "-batchmode", "-nographics", "-quit", "-projectPath", str(ROOT / "unity"),
                       "-executeMethod", f"ParkourRL.{method}", *arguments, "-logFile", str(log)]
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout)
        if done.returncode or not worked():
            text = done.stdout + done.stderr
            if log.is_file():
                text += log.read_text(encoding="utf-8", errors="replace")
            # Unity ends its log with pages of memory statistics.
            lines = [line for line in text.splitlines()
                     if engine == "godot" or any(word in line for word in UNITY_ERRORS)] or text.splitlines()
            raise RuntimeError(f"{engine} could not {doing}:\n" + "\n".join(lines[-20:]))


def read_scene(engine, exe, scene, timeout=900):
    """What export_level.gd or LevelExporter.cs says about a scene."""
    if engine == "godot" and (ROOT / "godot" / scene.removeprefix("res://")).is_file():
        # The file itself, because an exported player only has the scenes it was exported with.
        scene = str(ROOT / "godot" / scene.removeprefix("res://"))
    with tempfile.TemporaryDirectory(prefix="level_", ignore_cleanup_errors=True) as folder:
        out = Path(folder) / "level.json"
        arguments = [scene, str(out)] if engine == "godot" else ["-exportScene", scene, "-exportOut", str(out)]
        run_engine(engine, exe, "export_level.gd", "LevelExporter.Export", arguments, out.is_file,
                   f"export {scene}", timeout)
        return json.loads(out.read_text(encoding="utf-8"))


def matching(items, name):
    """The items with this path or, without one, the ones whose path ends in this name."""
    exact = [item for item in items if item["path"] == name]
    return exact or [item for item in items if item["path"].endswith("/" + name)]


def find_node(level, name):
    found = matching(level["nodes"], name)
    if not found:
        raise ValueError(f"The scene has no object {name!r}. See --list")
    if len(found) > 1:
        raise ValueError(f"Several objects are called {name!r}: " + ", ".join(n["path"] for n in found))
    return found[0]


def ground_at(level, name, corners):
    """The floor at an object: the top of a platform, or what is under a marker, which may float."""
    node = find_node(level, name)
    own = [item["triangles"] for item in level["objects"] if item["path"] == node["path"]]
    if own:
        corners = np.concatenate([np.array(triangles, int) for triangles in own]).reshape(-1, 3, 3)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    normal = np.cross(b - a, c - a)
    area = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
    floor = normal[:, 1] > 0.01 * np.linalg.norm(normal, axis=1)
    a, b, c, area = a[floor], b[floor], c[floor], area[floor]
    x, y, z = node["p"]
    u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / area
    v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / area
    heights = u * a[:, 1] + v * b[:, 1] + (1 - u - v) * c[:, 1]
    # A marker may be slightly sunk in the floor.
    highest = math.inf if own else y + 50
    heights = heights[(u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (heights <= highest)]
    if not len(heights):
        raise ValueError(f"There is no floor under {name!r}")
    return [round(x), round(float(heights.max())), round(z)]


def survives_godot(value):
    """Godot keeps the start in meters: a height of 15 comes back as 15.000001, and Mario begins in the air."""
    return np.float32(np.float32(value) / np.float32(100)) * np.float32(100) == value


def tidy(value, digits):
    """Without the noise of single precision, and whole where it is."""
    value = round(float(value), digits)
    return int(value) if value.is_integer() else value


def read_planet(raw):
    """A planet of a scene in the form of the tasks, with its scale and quarter turns applied."""
    shape, path = raw["shape"], raw["path"]
    axes = np.array(raw["axes"], float).reshape(3, 3).T
    scale = np.linalg.norm(axes, axis=0)
    if scale.min() < 1e-6:
        raise ValueError(f"{path} has no size")
    turn = axes / scale
    planet = {"shape": shape, "center": [tidy(v, 3) for v in raw["center"]]}
    if shape == "box":
        whole = np.abs(turn).round()
        if np.abs(np.abs(turn) - whole).max() > 1e-4:
            raise ValueError(f"{path} is turned. Boxes with gravity can only have quarter turns")
        planet["size"] = [tidy(v, 3) for v in whole @ (scale * raw["size"])]
    else:
        if np.ptp(scale) > 1e-4 * scale.max():
            raise ValueError(f"{path} is stretched. Only boxes can have a different scale on each axis")
        upright = turn[1, 1] if shape == "hollow" else abs(turn[1, 1])
        if shape != "sphere" and upright < 1 - 1e-6:
            raise ValueError(f"{path} is turned. The ring of a torus must lie flat, and a hollow planet open upward")
        lengths = {"sphere": ["radius"], "torus": ["major", "minor"], "hollow": ["radius", "inner"]}[shape]
        planet.update({name: tidy(raw[name] * scale[0], 3) for name in lengths})
    if min(planet.get("size") or [planet[name] for name in lengths]) <= 0:
        raise ValueError(f"{path} has no size")
    if shape == "torus" and planet["minor"] >= planet["major"]:
        raise ValueError(f"{path}: the tube is as thick as the ring")
    if shape == "hollow":
        if planet["inner"] >= planet["radius"]:
            raise ValueError(f"{path}: the cavity is larger than the planet")
        planet["opening"] = tidy(raw["opening"], 4)
        planet["inner_strength"] = tidy(raw["inner_strength"], 6)
    planet["strength"] = tidy(raw["strength"], 6)
    planet["falloff"] = tidy(raw["falloff"] * scale.mean(), 3)
    if planet["falloff"] < 0:
        raise ValueError(f"{path}: the falloff is negative")
    return planet


def planet_field(planet, point):
    """(distance from the surface, which way is up) at a point, as in compare_task.gd."""
    away = np.array(point, float) - planet["center"]
    length = np.linalg.norm(away)
    if planet["shape"] == "box":
        half = np.array(planet["size"]) / 2
        outside = away - np.clip(away, -half, half)
        if outside.any():
            return np.linalg.norm(outside), outside / np.linalg.norm(outside)
        axis = int((half - np.abs(away)).argmin())
        up = np.zeros(3)
        up[axis] = 1 if away[axis] >= 0 else -1
        return abs(away[axis]) - half[axis], up
    if planet["shape"] == "torus":
        flat = np.array([away[0], 0, away[2]])
        around = np.linalg.norm(flat)
        ring = flat / around if around > 1e-6 else np.array([1.0, 0, 0])
        away = away - ring * planet["major"]
        length = np.linalg.norm(away)
        return length - planet["minor"], away / length if length > 1e-6 else np.array([0, 1.0, 0])
    up = away / length if length > 1e-6 else np.array([0, 1.0, 0])
    if planet["shape"] == "hollow" and length < (planet["radius"] + planet["inner"]) / 2:
        return planet["inner"] - length, -up
    return length - planet["radius"], up


def planet_ground(level, planets, name):
    """The closest point of a planet to an object, and which way is up there."""
    node = find_node(level, name)
    if any(raw["path"] == node["path"] for raw in level["planets"]):
        raise ValueError(f"{name!r} is a planet, which has no single top. Put an empty object on it instead")
    distance, up = min((planet_field(planet, node["p"]) for planet in planets), key=lambda found: found[0])
    return [round(float(x)) for x in np.array(node["p"]) - distance * up], up


def imported_markers(level):
    """The start and the waypoints that import_scene.py leaves in a scene."""
    markers = {item["path"].rsplit("/", 1)[-1]: item["path"] for item in level["nodes"]
               if re.search(r"(^|/)Markers/(Spawn|Waypoint_\d+)$", item["path"])}
    spawn = markers.pop("Spawn", None)
    return spawn, [markers[name] for name in sorted(markers, key=lambda name: int(name.split("_")[1]))]


def make_task(level, name, spawn=None, waypoints=None, route=False, exclude=(), agents=None, max_decisions=None,
              radius=None, fall_below=None, settings=None):
    """Returns the task and a list of warnings. The markers of an imported scene are used as
    they are; objects that are named are moved to the floor. `settings` is a task to take the
    rewards and limits from."""
    own_spawn, own_waypoints = imported_markers(level)
    exact = {path for path, named in ((own_spawn, spawn), *((w, waypoints) for w in own_waypoints)) if not named}
    spawn, waypoints = spawn or own_spawn, waypoints or own_waypoints
    if not spawn or not waypoints:
        raise ValueError("Set --spawn and --waypoints: only imported scenes have markers for them. See --list")
    settings = {"agents": 8, "ticks_per_decision": 4, "max_decisions": 400, "waypoint_radius": 200,
                "rewards": REWARDS, "fall_below": None, "death_floor": None, **(settings or {})}
    agents = agents or settings["agents"]
    max_decisions = max_decisions or settings["max_decisions"]
    radius = radius or settings["waypoint_radius"]
    fall_below = settings["fall_below"] if fall_below is None else fall_below
    warnings = list(level["warnings"])
    objects, planets = level["objects"], level.get("planets") or []
    for unwanted in exclude:
        found = matching([*objects, *planets], unwanted)
        if not found:
            raise ValueError(f"No surfaces are called {unwanted!r}. See --list")
        objects = [item for item in objects if item not in found]
        planets = [item for item in planets if item not in found]
    if planets:
        if objects:
            warnings.append(f"{MIXED}, so those were left out")
        return planet_task(level, name, spawn, waypoints, exact, route, planets,
                           agents, max_decisions, radius, fall_below, settings), warnings
    corners, surfaces = [], []
    for item in objects:
        triangles = np.array(item["triangles"], int).reshape(-1, 3, 3)
        flat = (np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) == 0).all(axis=1)
        if flat.any():
            warnings.append(f"{item['path']}: {flat.sum()} triangles without area were left out")
        if item["terrain"] or item["force"]:
            warnings.append(f"{item['path']}: tasks have no terrain type or force, so those were lost")
        corners.append(triangles[~flat])
        surfaces += [item["surface"]] * int((~flat).sum())
    if not surfaces:
        raise ValueError("The scene has no static surfaces for libsm64")
    corners = np.concatenate(corners)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    levels = {int(h) for h in corners[(normals[:, 1] > 0) & (normals[:, [0, 2]] == 0).all(axis=1), 0, 1]}
    tied = sorted(h for h in levels if h + PROBE_HEIGHT in levels)
    if tied:
        warnings.append(f"there are floors exactly {PROBE_HEIGHT} units above the ones at {tied}. That is the height "
                        "of the ground samples, and Unity and Godot may round it differently: move them one unit")
    vertices, triangles = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    triangles = triangles.reshape(-1, 3)

    # So that Mario starts at the same place in every engine, move him a few units where needed.
    def position(marker):
        return [round(x) for x in find_node(level, marker)["p"]] if marker in exact else ground_at(level, marker, corners)

    start = [next(v for v in itertools.count(value) if survives_godot(v)) for value in position(spawn)]
    points = [position(w) for w in waypoints]
    if route:
        shape = ([tuple(v) for v in vertices.tolist()], [tuple(t) for t in triangles.tolist()], surfaces)
        clear, found, here = straight_path(*shape), [], start
        for target in points:
            try:
                path, _ = find_route(*shape, here, target)
            except ValueError as error:
                raise ValueError(f"{error}. --route only finds ways to walk, with short jumps: for longer "
                                 "ones leave it out and name the platforms as waypoints") from None
            # The route ends at the closest point of its grid. The target itself is exact.
            found += [[round(x) for x in p] for p in space_waypoints(path, WAYPOINT_SPACING, clear)[:-1]] + [target]
            here = target
        points = [p for p, after in zip(found, found[1:]) if math.dist(p, after) > radius] + found[-1:]
        while len(points) > 1 and math.dist(start, points[0]) <= radius:
            points.pop(0)
    for a, b in zip([start, *points], points):
        if math.dist(a, b) <= radius:
            raise ValueError(f"{a} and {b} are within the waypoint radius of {radius}")

    lost = min(p[1] for p in [start, *points]) - FALL if fall_below is None else fall_below
    floor = min(lost, int(vertices[:, 1].min())) - DEATH_FLOOR
    if settings["death_floor"] is not None:
        floor = min(floor, settings["death_floor"])
    task = {"name": name, "agents": agents, "ticks_per_decision": settings["ticks_per_decision"], "max_decisions": max_decisions,
            "spawn": start, "waypoint_radius": radius, "fall_below": lost,
            "death_floor": floor, "rewards": settings["rewards"],
            "waypoints": [{"p": p} for p in points], "vertices": vertices.ravel().tolist(),
            "triangles": triangles.ravel().tolist(), "surfaces": surfaces}
    return task, warnings


def planet_task(level, name, spawn, waypoints, exact, route, planets, agents, max_decisions, radius, fall_below, settings):
    """The task of a scene with planets, where the ground and the way up depend on the place."""
    if route:
        raise ValueError("--route only knows floors, not planets: name the waypoints instead")
    planets = [read_planet(raw) for raw in planets]

    def position(marker):
        return [round(x) for x in find_node(level, marker)["p"]] if marker in exact \
            else planet_ground(level, planets, marker)[0]

    start, points = position(spawn), [position(w) for w in waypoints]
    # As on the floors of the other scenes, but away from the ground instead of toward +y.
    _, up = min((planet_field(planet, start) for planet in planets), key=lambda found: found[0])
    start = [next(v for v in itertools.count(value, 1 if way >= 0 else -1) if survives_godot(v))
             for value, way in zip(start, up)]
    for a, b in zip([start, *points], points):
        if math.dist(a, b) <= radius:
            raise ValueError(f"{a} and {b} are within the waypoint radius of {radius}")
    return {"name": name, "agents": agents, "ticks_per_decision": settings["ticks_per_decision"],
            "max_decisions": max_decisions, "spawn": start, "waypoint_radius": radius,
            "fall_below": NOWHERE if fall_below is None else fall_below, "death_floor": NOWHERE,
            "rewards": settings["rewards"], "waypoints": [{"p": p} for p in points], "boxes": [], "planets": planets}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=["godot", "unity"])
    parser.add_argument("--exe", help="The Godot (.NET) or Unity editor")
    parser.add_argument("--scene", help="res://... in Godot, Assets/... in Unity")
    parser.add_argument("--raw", type=Path, help="Read what the engine wrote before instead of opening it")
    parser.add_argument("--save-raw", type=Path, help="Keep what the engine writes, for --raw")
    parser.add_argument("--list", action="store_true", help="Show the surfaces and objects of the scene and stop")
    parser.add_argument("--spawn", help="Object where Mario starts (default: the marker of an imported scene)")
    parser.add_argument("--waypoints", nargs="+", metavar="OBJECT", help="Objects to reach, in order. The last is the goal")
    parser.add_argument("--route", action="store_true", help="Add waypoints along a walkable way between them")
    parser.add_argument("--exclude", nargs="+", default=[], metavar="OBJECT", help="Surfaces to leave out")
    parser.add_argument("--settings", type=Path, help="Task file to take the rewards and limits from")
    parser.add_argument("--agents", type=int, help="Default: 8")
    parser.add_argument("--max-decisions", type=int, help="Default: 400")
    parser.add_argument("--radius", type=int, help="How near a waypoint counts, in libsm64 units (default: 200)")
    parser.add_argument("--fall-below", type=int, help=f"Height where Mario is lost (default: {FALL} below the course)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.raw and not (args.exe and args.scene):
        parser.error("Set --exe and --scene, or --raw")
    if not args.list and not args.out:
        parser.error("Set --out or --list")

    try:
        level = json.loads(args.raw.read_text(encoding="utf-8")) if args.raw \
            else read_scene(args.engine, args.exe, args.scene)
        if args.save_raw:
            args.save_raw.write_text(json.dumps(level), encoding="utf-8")
        if args.list:
            print("Surfaces:")
            for item in level["objects"]:
                print(f"  {item['path']}: {len(item['triangles']) // 9} triangles, type {item['surface']:#06x}")
            for raw in level.get("planets") or []:
                print(f"  {raw['path']}: planet, {raw['shape']}")
            print("Objects (libsm64 units):")
            for node in level["nodes"]:
                print(f"  {node['path']}: {[round(x) for x in node['p']]}")
            for warning in level["warnings"]:
                print("Warning:", warning)
            return
        task, warnings = make_task(level, args.out.stem, args.spawn, args.waypoints, args.route, args.exclude,
                                   args.agents, args.max_decisions, args.radius, args.fall_below,
                                   json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else None)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(task) + "\n", encoding="utf-8")
    for warning in warnings:
        print("Warning:", warning)
    level = f"{len(task['planets'])} planets" if task.get("planets") else f"{len(task['surfaces'])} triangles"
    print(f"{args.out}: {level}, {len(task['waypoints'])} waypoints, "
          f"from {task['spawn']} to {task['waypoints'][-1]['p']}, lost below {task['fall_below']}")


if __name__ == "__main__":
    main()
