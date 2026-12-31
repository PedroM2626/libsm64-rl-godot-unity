"""Task files to scenes and back. The live test needs Godot or the exported player."""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "comparison"))
sys.path.insert(0, str(ROOT / "tests"))
from export_level import make_task, read_scene, run_engine  # noqa: E402
from import_scene import as_box, make_scene, pieces_of  # noqa: E402
from native.engine import static_triangles  # noqa: E402
from test_export_level import EXTENSION, GODOT  # noqa: E402

PARKOUR = json.loads((ROOT / "comparison/tasks/parkour.json").read_text(encoding="utf-8"))

SHAPES = json.loads((ROOT / "comparison/tasks/shapes.json").read_text(encoding="utf-8"))


def corners_of(task):
    triangles, kinds, ground = static_triangles(task)
    return triangles[:ground].reshape(-1, 3, 3).astype(int), kinds[:ground]


def without_defaults(task):
    """The task with every property of its planets written out."""
    names = {"sphere": ["radius"], "box": ["size"], "torus": ["major", "minor"], "hollow": ["radius", "inner", "opening", "inner_strength"]}
    return {**task, "planets": [{k: p[k] for k in ("shape", "center", "strength", "falloff", *names[p["shape"]])}
                                for p in make_scene(task)[0]["planets"]]}


def as_mesh(corners, kinds):
    """The task of these triangles, as a mesh."""
    return {**PARKOUR, "boxes": [], "vertices": corners.ravel().tolist(),
            "triangles": list(range(3 * len(corners))), "surfaces": [int(k) for k in kinds]}


def canonical(corners, kinds):
    """The triangles in an order that does not depend on where they or their corners start."""
    result = []
    for triangle, kind in zip(corners.tolist(), kinds):
        first = triangle.index(min(triangle))
        result.append((int(kind), triangle[first:] + triangle[:first]))
    return sorted(result)


def test_boxes_are_recognized():
    corners, kinds = corners_of(PARKOUR)
    pieces = pieces_of(as_mesh(corners, kinds))
    assert [(p["center"], p["size"]) for p in pieces] == [(b["center"], b["size"]) for b in PARKOUR["boxes"]]
    one = corners[:12]
    assert as_box(one)
    assert not as_box(one[:, ::-1]), "this one is inside out"
    assert not as_box(one[:11])
    doubled = one.copy()
    doubled[0] = doubled[1]
    assert not as_box(doubled), "this one has a hole"
    slanted = one.copy()
    slanted[slanted[:, :, 1] == slanted[:, :, 1].max()] += [5, 0, 0]
    assert not as_box(slanted)


def test_meshes_keep_every_triangle():
    corners, kinds = corners_of(PARKOUR)
    # One face burns, so no box is left whole there. Another box loses a triangle.
    kinds = kinds.copy()
    kinds[0:2] = 1
    keep = np.arange(len(kinds)) != 15
    corners, kinds = corners[keep], kinds[keep]
    pieces = pieces_of(as_mesh(corners, kinds))
    meshes = [p for p in pieces if not p["box"]]
    assert sorted(p["surface"] for p in meshes) == [0, 0, 1]
    assert len({p["name"] for p in pieces}) == len(pieces)
    found = [np.reshape(p["vertices"], (-1, 3))[np.reshape(p["triangles"], (-1, 3))] + p["center"] for p in meshes]
    found_kinds = [p["surface"] for p in meshes for _ in range(len(p["triangles"]) // 3)]
    assert canonical(np.concatenate(found), found_kinds) == canonical(corners[:23], kinds[:23])


def test_planets():
    level, warnings = make_scene(SHAPES)
    assert not level["pieces"] and not warnings
    assert [p["shape"] for p in level["planets"]] == ["sphere", "box", "torus", "hollow"]
    assert [p["inner_strength"] for p in level["planets"]] == [1, 0.7, 1, 0.6]
    # Every number is there, because JsonUtility would read a missing one as 0.
    assert len({tuple(sorted(p)) for p in level["planets"]}) == 1
    _, warnings = make_scene({**SHAPES, "boxes": PARKOUR["boxes"]})
    assert len(warnings) == 1 and "planets" in warnings[0]
    with pytest.raises(ValueError, match="cone"):
        make_scene({**SHAPES, "planets": [{"shape": "cone", "center": [0, 0, 0]}]})
    with pytest.raises(ValueError, match="neither"):
        make_scene({**SHAPES, "planets": []})


def test_markers_need_an_imported_scene():
    level = {"objects": [], "nodes": [{"path": "Spawn", "p": [0, 0, 0]}], "warnings": []}
    with pytest.raises(ValueError, match="only imported scenes"):
        make_task(level, "t")


@pytest.mark.parametrize("scene", ["Assets/a.unity", "res://a.txt", "res://../a.tscn"])
def test_scene_path_is_checked(scene):
    done = subprocess.run([sys.executable, ROOT / "comparison/import_scene.py", "godot", "--exe", "none",
                           "--task", "parkour", "--scene", scene], capture_output=True, text=True)
    assert done.returncode == 2 and "--scene must be" in done.stderr


def test_existing_scene_is_kept():
    scene = ROOT / "godot/rl_parkour/parkour_env.tscn"
    before = scene.read_bytes()
    done = subprocess.run([sys.executable, ROOT / "comparison/import_scene.py", "godot", "--exe", "none",
                           "--task", "parkour", "--scene", "res://rl_parkour/parkour_env.tscn"],
                          capture_output=True, text=True)
    assert done.returncode == 1 and "--force" in done.stderr
    assert scene.read_bytes() == before


@pytest.mark.skipif(not GODOT, reason="needs Godot (set GODOT) with the compiled extension, or the exported player")
def test_godot_round_trip(tmp_path):
    corners, kinds = corners_of(PARKOUR)
    kinds = kinds.copy()
    kinds[:12] = 40  # a type of the original game
    kinds[12:14] = 1
    original = as_mesh(corners, kinds)
    level, _ = make_scene(original)
    pieces, scene = tmp_path / "pieces.json", tmp_path / "scene.tscn"
    pieces.write_text(json.dumps(level), encoding="utf-8")
    run_engine("godot", GODOT, "import_level.gd", None, [str(pieces), str(scene)], scene.is_file, "build", 60)
    task, _ = make_task(read_scene("godot", GODOT, str(scene), 60), "parkour", settings=original)
    for key in ("spawn", "waypoints", "rewards", "fall_below", "death_floor", "waypoint_radius", "max_decisions"):
        assert task[key] == original[key], key
    copy, copy_kinds = corners_of(task)
    meshes = sum(len(p["triangles"]) // 3 for p in level["pieces"] if not p["box"])
    assert meshes == 12 and len(copy) == len(corners)
    # Godot cuts the faces of its boxes along the other diagonal, so those are compared as boxes.
    assert sorted(copy_kinds) == sorted(kinds)
    again = make_scene(task)[0]["pieces"]
    simple = lambda ps: sorted((p["surface"], p["box"], p["center"], p.get("size") or p["vertices"]) for p in ps)  # noqa: E731
    assert simple(again) == simple(level["pieces"])


@pytest.mark.skipif(not (os.environ.get("GODOT") and EXTENSION), reason="needs the Godot editor (set GODOT) with the compiled extension")
@pytest.mark.parametrize("name", ["galaxy", "shapes"])
def test_godot_planets_round_trip(tmp_path, name):
    original = json.loads((ROOT / f"comparison/tasks/{name}.json").read_text(encoding="utf-8"))
    level, _ = make_scene(original)
    pieces, scene = tmp_path / "pieces.json", tmp_path / "scene.tscn"
    pieces.write_text(json.dumps(level), encoding="utf-8")
    run_engine("godot", GODOT, "import_level.gd", None, [str(pieces), str(scene)], scene.is_file, "build", 60)
    task, warnings = make_task(read_scene("godot", GODOT, str(scene), 60), name, settings=original)
    assert not warnings
    assert without_defaults(task) == without_defaults(original)
