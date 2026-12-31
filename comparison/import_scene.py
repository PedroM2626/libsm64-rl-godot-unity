"""Turns a task file into a scene that can be edited in Godot or Unity.

  python comparison/import_scene.py unity --exe <Unity.exe> --task parkour
  python comparison/import_scene.py godot --exe <godot> --task comparison/tasks/local/bob.json

The scene has the static surfaces, cut into pieces that can be moved on their own, the planets,
and markers for the start and the waypoints. After editing it, export_level.py makes a task of it again.
Close the Unity Editor first.
"""
import argparse
import colorsys
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from export_level import MIXED, ROOT, SHAPES, run_engine

# git ignores these, because levels of the original game must not be shared.
FOLDERS = {"godot": "res://local_levels", "unity": "Assets/LocalLevels"}
# What a planet has where the task says nothing, in libsm64 units.
PLANET = {"shape": "sphere", "radius": 600, "size": [600, 600, 600], "major": 500, "minor": 200, "inner": 450,
          "opening": 40, "strength": 1.0, "falloff": 0}
SUFFIXES = {"godot": ".tscn", "unity": ".unity"}


def color(surface):
    """Gray for the default surface, and a color of its own for every other type."""
    return [0.7, 0.7, 0.7] if not surface else [round(c, 3) for c in colorsys.hsv_to_rgb(surface * 0.618 % 1, 0.6, 0.85)]


def as_box(corners):
    """(center, size) if these triangles are exactly the outside of a box along the axes."""
    if len(corners) != 12:
        return None
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    size, center = high - low, (low + high) / 2
    if not size.all() or not ((corners == low) | (corners == high)).all():
        return None
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    faces = set()
    for normal, triangle in zip(normals, corners):
        axis = int(np.abs(normal).argmax())
        side = int(np.sign(normal[axis]))
        if np.count_nonzero(normal) != 1 or side * (triangle[0][axis] - center[axis]) <= 0:
            return None
        # The two halves of a face lack opposite corners.
        middle = triangle.sum(axis=0) - (low + high) * 1.5
        faces.add((axis, side, tuple(np.sign(np.delete(middle, axis)))))
    halves = {}
    for axis, side, lean in faces:
        halves.setdefault((axis, side), []).append(np.array(lean))
    if len(halves) != 6 or any(len(pair) != 2 or (pair[0] + pair[1]).any() for pair in halves.values()):
        return None
    return center.tolist(), size.tolist()


def pieces_of(task):
    """The surfaces of the task as pieces: triangles of one type that share corners stay together."""
    pieces = [{"box": True, "surface": 0, "center": box["center"], "size": box["size"]}
              for box in task.get("boxes") or []]
    surfaces = np.array(task.get("surfaces") or [], int)
    if len(surfaces):
        # Whole units, halves up, like the engines.
        points = np.floor(np.array(task["vertices"], float).reshape(-1, 3) + 0.5).astype(int)
        corners = points[np.array(task["triangles"], int).reshape(-1, 3)]
        parent = {}

        def find(key):
            while parent.setdefault(key, key) != key:
                parent[key] = key = parent[parent[key]]
            return key

        keys = [[(surface, *corner) for corner in triangle]
                for surface, triangle in zip(surfaces.tolist(), corners.tolist())]
        for a, b, c in keys:
            parent[find(b)] = find(a)
            parent[find(c)] = find(a)
        groups = {}
        for i, (first, *_) in enumerate(keys):
            groups.setdefault(find(first), []).append(i)
        for members in groups.values():
            own = corners[members]
            piece = {"box": False, "surface": int(surfaces[members[0]])}
            box = as_box(own)
            if box:
                piece.update(box=True, center=box[0], size=box[1])
            else:
                center = (own.min(axis=(0, 1)) + own.max(axis=(0, 1))) // 2
                vertices, triangles = np.unique(own.reshape(-1, 3) - center, axis=0, return_inverse=True)
                piece.update(center=center.tolist(), vertices=vertices.ravel().tolist(),
                             triangles=triangles.ravel().tolist())
            pieces.append(piece)
    for number, piece in enumerate(pieces):
        kind = f"_{piece['surface']:02x}" if piece["surface"] else ""
        piece["name"] = f"{'Box' if piece['box'] else 'Mesh'}_{number:03}{kind}"
        piece["color"] = color(piece["surface"])
    return pieces


def planets_of(task):
    """The planets of the task with every number that a shape can have, used or not."""
    planets = []
    for number, planet in enumerate(task.get("planets") or []):
        full = {**PLANET, "inner_strength": planet.get("strength", 1.0), **planet}
        if full["shape"] not in SHAPES:
            raise ValueError(f"Unknown planet shape {full['shape']}")
        full["name"] = f"Planet_{number:03}"
        full["color"] = [round(c, 3) for c in colorsys.hsv_to_rgb((0.08 + 0.23 * number) % 1, 0.55, 0.75)]
        planets.append(full)
    return planets


def make_scene(task):
    """What import_level.gd and LevelImporter.cs build, and a list of warnings."""
    pieces, planets = pieces_of(task), planets_of(task)
    if not pieces and not planets:
        raise ValueError("The task has neither static surfaces nor planets")
    warnings = [MIXED] if pieces and planets else []
    markers = [{"name": "Spawn", "p": task["spawn"]}]
    markers += [{"name": f"Waypoint_{i:03}", "p": w["p"]} for i, w in enumerate(task["waypoints"])]
    return {"name": "Level", "pieces": pieces, "planets": planets, "markers": markers}, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=["godot", "unity"])
    parser.add_argument("--exe", required=True, help="The Godot (.NET) or Unity editor")
    parser.add_argument("--task", required=True, help="A task file, or the name of one of comparison/tasks")
    parser.add_argument("--scene", help="Where to save it: res://... in Godot, Assets/... in Unity "
                                        f"(default: {FOLDERS['godot']} or {FOLDERS['unity']}, which git ignores)")
    parser.add_argument("--force", action="store_true", help="Replace the scene if it exists")
    args = parser.parse_args()
    tasks = ROOT / "comparison" / "tasks"
    path = next((p for p in (Path(args.task), tasks / f"{args.task}.json", tasks / "local" / f"{args.task}.json")
                 if p.is_file()), None)
    if not path:
        parser.error(f"There is no task {args.task}")
    prefix, suffix = FOLDERS[args.engine].split("/")[0] + "/", SUFFIXES[args.engine]
    scene = args.scene or f"{FOLDERS[args.engine]}/{path.stem}{suffix}"
    if args.engine == "godot":
        prefix = "res://"
    if not scene.startswith(prefix) or not scene.endswith(suffix) or ".." in scene:
        parser.error(f"--scene must be {prefix}...{suffix}")
    file = ROOT / args.engine / scene.removeprefix("res://")
    if file.exists() and not args.force:
        sys.exit(f"{file} exists and may have your changes. Use --force to replace it, or another --scene")

    try:
        level, warnings = make_scene(json.loads(path.read_text(encoding="utf-8")))
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="level_", ignore_cleanup_errors=True) as folder:
            pieces = Path(folder) / "pieces.json"
            pieces.write_text(json.dumps(level), encoding="utf-8")
            before = file.stat().st_mtime_ns if file.exists() else None
            arguments = [str(pieces), str(file)] if args.engine == "godot" \
                else ["-importPieces", str(pieces), "-importScene", scene]
            run_engine(args.engine, args.exe, "import_level.gd", "LevelImporter.Import", arguments,
                       lambda: file.is_file() and file.stat().st_mtime_ns != before, f"build {scene}")
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
    for warning in warnings:
        print("Warning:", warning)
    if path.resolve().parent == tasks / "local" and args.scene:
        print("Warning: this task is in tasks/local. If it comes from the original game, do not commit the scene")
    boxes = sum(piece["box"] for piece in level["pieces"])
    print(f"{scene}: {boxes} boxes, {len(level['pieces']) - boxes} meshes, "
          f"{len(level['planets'])} planets, {len(level['markers']) - 1} waypoints")


if __name__ == "__main__":
    main()
