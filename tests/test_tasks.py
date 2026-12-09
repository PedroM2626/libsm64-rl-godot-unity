"""The task files must describe courses that can be played."""

import json
import math
import pathlib

import pytest

TASKS = sorted((pathlib.Path(__file__).resolve().parent.parent / "comparison/tasks").glob("*.json"))
REWARDS = {"progress", "step", "waypoint", "goal", "fall"}


def on_a_box(point, task):
    """Whether the point is on or above the top of a box."""
    return any(all(abs(point[i] - box["center"][i]) <= box["size"][i] / 2 for i in (0, 2))
               and point[1] >= box["center"][1] + box["size"][1] / 2
               for box in task.get("boxes", []))


def height_above(point, planet):
    """How far the point is from the surface of the planet, worked out here on its own."""
    x, y, z = (point[i] - planet["center"][i] for i in range(3))
    shape = planet.get("shape", "sphere")
    if shape == "box":
        half = [size / 2 for size in planet["size"]]
        return math.dist((x, y, z), [max(-h, min(h, v)) for v, h in zip((x, y, z), half)])
    if shape == "torus":
        return math.hypot(math.hypot(x, z) - planet["major"], y) - planet["minor"]
    if shape == "hollow":
        # The shell is solid between the two radii; the cavity is its other side.
        return min(abs(math.dist((x, y, z), (0, 0, 0)) - planet["radius"]),
                   abs(math.dist((x, y, z), (0, 0, 0)) - planet["inner"]))
    return math.dist((x, y, z), (0, 0, 0)) - planet["radius"]


def near_a_planet(point, task):
    return any(-1 <= height_above(point, planet) <= 200 for planet in task.get("planets", []))


def test_there_are_tasks():
    assert {path.stem for path in TASKS} >= {"parkour", "galaxy", "shapes"}


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_planets(path):
    shapes = {"sphere": {"radius"}, "box": {"size"}, "torus": {"major", "minor"},
              "hollow": {"radius", "inner"}}
    for planet in json.loads(path.read_text(encoding="utf-8")).get("planets", []):
        shape = planet.get("shape", "sphere")
        assert shape in shapes, shape
        assert shapes[shape] <= set(planet), f"a {shape} needs {shapes[shape]}"
        assert planet.get("strength", 1.0) > 0 and planet.get("inner_strength", 1.0) > 0
        if shape == "hollow":
            assert 0 < planet["inner"] < planet["radius"]
            assert 0 < planet.get("opening", 40) < 90, "the opening must be on the top, and not all of it"
        if shape == "torus":
            assert planet["minor"] < planet["major"]


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_task_file(path):
    task = json.loads(path.read_text(encoding="utf-8"))
    assert task["agents"] > 0 and task["ticks_per_decision"] > 0 and task["max_decisions"] > 0
    assert set(task["rewards"]) == REWARDS
    # compare.py counts a reward above 5 as reaching the goal.
    assert task["rewards"]["goal"] > 5 + 1 > task["rewards"]["waypoint"]
    assert len(task["waypoints"]) >= 2
    ground = near_a_planet if task.get("planets") else on_a_box
    assert ground(task["spawn"], task), "the start is not over the course"
    for number, waypoint in enumerate(task["waypoints"]):
        assert ground(waypoint["p"], task), f"waypoint {number} is not over the course"
    points = [task["spawn"]] + [w["p"] for w in task["waypoints"]]
    for a, b in zip(points, points[1:]):
        assert math.dist(a, b) > task["waypoint_radius"], "two waypoints are reached at once"
