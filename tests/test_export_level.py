"""The exporter of scenes to task files. The live test needs Godot or the exported player."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "comparison"))
from export_level import find_node, make_task, read_scene, survives_godot  # noqa: E402

PLAYER = ROOT / "godot" / "export" / "win64" / "libsm64-godot-demo.exe"
# The editor needs the compiled extension, which is not in git. The player brings its own.
SYSTEM = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
EXTENSION = any((ROOT / "godot/addons/libsm64_godot/extension/bin").glob(f"libsm64gd.{SYSTEM}.template_debug*"))
GODOT = (os.environ.get("GODOT") if EXTENSION else None) or (str(PLAYER) if PLAYER.is_file() else None)


def floor(path, x0, x1, y, **properties):
    """A floor, 600 wide, that faces up."""
    a, b, c, d = [x0, y, -300], [x0, y, 300], [x1, y, 300], [x1, y, -300]
    return {"path": path, "surface": 0, "terrain": 0, "force": 0, "triangles": sum([a, b, c, a, c, d], []), **properties}


def level(*objects, **markers):
    nodes = [{"path": item["path"], "p": [(item["triangles"][0] + item["triangles"][6]) / 2, item["triangles"][1] - 500, 0]}
             for item in objects]
    return {"objects": list(objects), "nodes": nodes + [{"path": k, "p": p} for k, p in markers.items()], "warnings": []}


def test_task_of_a_scene():
    scene = level(floor("World/Start", -500, 500, 0), floor("World/Lava", 700, 1700, 100, surface=1),
                  Spawn=[0, 340, 10], Goal=[1500, 163, 0])
    task, warnings = make_task(scene, "made_up", "Spawn", ["Lava", "Goal"])
    assert warnings == []
    # A marker is moved down to the floor. A platform stands for its top, wherever its pivot is.
    assert task["spawn"] == [0, 0, 10]
    assert [w["p"] for w in task["waypoints"]] == [[1200, 100, 0], [1500, 100, 0]]
    assert task["surfaces"] == [0, 0, 1, 1]
    corners = np.reshape(task["vertices"], (-1, 3))[np.reshape(task["triangles"], (-1, 3))]
    assert corners.reshape(-1).tolist() == [v for item in scene["objects"] for v in item["triangles"]]
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] > 0).all()
    assert task["death_floor"] < task["fall_below"] < 0
    json.dumps(task)

    fewer, _ = make_task(scene, "made_up", "Spawn", ["Start"], exclude=["Lava"], radius=5)
    assert fewer["surfaces"] == [0, 0]


def test_mistakes_are_explained():
    scene = level(floor("A/Block", -500, 500, 0), floor("B/Block", 700, 1700, 0), Spawn=[0, 50, 0], Far=[9000, 0, 0])
    with pytest.raises(ValueError, match="no object 'Nope'"):
        make_task(scene, "t", "Nope", ["Spawn"])
    with pytest.raises(ValueError, match="Several objects"):
        make_task(scene, "t", "Spawn", ["Block"])
    with pytest.raises(ValueError, match="no floor under 'Far'"):
        make_task(scene, "t", "Spawn", ["Far"])
    with pytest.raises(ValueError, match="No surfaces"):
        make_task(scene, "t", "Spawn", ["B/Block"], exclude=["Nope"])
    with pytest.raises(ValueError, match="waypoint radius"):
        make_task(scene, "t", "Spawn", ["A/Block"])
    assert find_node(scene, "B/Block")["path"] == "B/Block"


def test_what_tasks_cannot_hold_is_reported():
    flat = [0, 0, 0, 1, 0, 0, 2, 0, 0]
    base = floor("Ice", -500, 500, 0, terrain=2)
    base["triangles"] = base["triangles"] + flat
    task, warnings = make_task(level(base, floor("Top", 700, 1700, 200)), "t", "Ice", ["Top"])
    assert len(task["surfaces"]) == 4
    assert len(warnings) == 3
    for text in ("without area", "terrain type", "exactly 200"):
        assert any(text in warning for warning in warnings)


def test_start_is_the_same_in_godot():
    assert not survives_godot(15) and survives_godot(16)
    task, _ = make_task(level(floor("Low", -500, 500, 15), floor("Next", 700, 1700, 15)), "t", "Low", ["Next"])
    assert task["spawn"] == [0, 16, 0]


def test_route():
    scene = level(floor("Path", -500, 2500, 0), Spawn=[-300, 50, 0], Goal=[2300, 50, 0], Island=[6000, 50, 0])
    task, _ = make_task(scene, "t", "Spawn", ["Goal"], route=True)
    places = [w["p"] for w in task["waypoints"]]
    assert len(places) > 2 and places[-1] == [2300, 0, 0]
    assert all(a[0] < b[0] for a, b in zip(places, places[1:]))
    scene = level(floor("Path", -500, 500, 0), floor("Island", 5000, 6000, 0), Spawn=[0, 50, 0])
    with pytest.raises(ValueError, match="leave it out"):
        make_task(scene, "t", "Spawn", ["Island"], route=True)


@pytest.mark.skipif(not GODOT, reason="needs Godot (set GODOT) with the compiled extension, or the exported player")
def test_godot_scene():
    scene = read_scene("godot", GODOT, "res://rl_parkour/parkour_env.tscn", timeout=60)
    assert [item["path"] for item in scene["objects"]] == [f"Platforms/{n}Platform" for n in ("Start", "Mid", "End")]
    # The middle platform is a box of 10 x 1 x 10 m at (0, 2, -7) in Godot.
    corners = np.reshape(scene["objects"][1]["triangles"], (-1, 3, 3))
    assert corners.min(axis=(0, 1)).tolist() == [-1200, 150, -500]
    assert corners.max(axis=(0, 1)).tolist() == [-200, 250, 500]
    outward = corners.mean(axis=1) - [-700, 200, 0]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert ((normals * outward).sum(axis=1) > 0).all(), "the faces must look out of the box"
    task, _ = make_task(scene, "godot", "RLMario", ["MidPlatform", "Target"])
    assert task["spawn"] == [0, 50, 0] and task["waypoints"][-1]["p"] == [-1500, 450, 0]
