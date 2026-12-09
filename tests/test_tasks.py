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


def near_a_planet(point, task):
    return any(-1 <= math.dist(point, planet["center"]) - planet["radius"] <= 200
               for planet in task.get("planets", []))


def test_there_are_tasks():
    assert {path.stem for path in TASKS} >= {"parkour", "galaxy"}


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
