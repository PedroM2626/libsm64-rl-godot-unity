"""The bookkeeping of comparison/compare.py, without any engine."""

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "comparison"))
compare = pytest.importorskip("compare")


def observations(shares):
    values = np.zeros((len(shares), compare.OBSERVATION_SIZE))
    values[:, -1] = shares
    return values


def test_episodes():
    episodes = compare.Episodes(2, 10)
    assert episodes.step(observations([0.1, 0.0]), np.array([1.0, 0.5]), np.array([False, False])) == {}
    # The first Mario reaches the goal and the second one falls. Their observations
    # are already those of the next episodes.
    finished = episodes.step(observations([0.0, 0.0]), np.array([11.0, -2.0]), np.array([True, True]))
    assert finished[0] == (12.0, 2, True, 1.0)
    assert finished[1] == (-1.5, 2, False, 0.0)
    finished = episodes.step(observations([0.0, 0.0]), np.array([0.0, 0.0]), np.array([True, False]))
    assert finished[0] == (0.0, 1, False, 0.0)


def test_progress_is_the_farthest_waypoint_reached():
    episodes = compare.Episodes(1, 10)
    episodes.step(observations([0.3]), np.array([1.0]), np.array([False]))
    finished = episodes.step(observations([0.0]), np.array([-2.0]), np.array([True]))
    assert finished[0][3] == pytest.approx(0.3)


def test_first_difference():
    a = [(np.zeros(3), 1.0), (np.ones(3), 0.0), (None, -2.0)]
    assert compare.first_difference(a, list(a), 1e-3) is None
    assert compare.first_difference(a, [a[0], (np.ones(3) * 1.1, 0.0), a[2]], 1e-3) == 1
    assert compare.first_difference(a, [a[0], (None, 0.0)], 1e-3) == 1
    assert compare.first_difference(a, a[:2], 1e-3) == 2


def test_random_inputs_depend_only_on_the_mario_and_the_episode():
    one, other = compare.episode_actions(3, 1, 50), compare.episode_actions(3, 1, 50)
    assert len(one) >= 50 and np.array_equal(one, other)
    assert not np.array_equal(one[:20], compare.episode_actions(3, 2, 50)[:20])


def test_pilot_heads_for_the_waypoint():
    observation = np.zeros(compare.OBSERVATION_SIZE)
    observation[0], observation[12] = 0.5, 1.0  # ahead on the x axis, on the ground
    action = compare.pilot(observation, 0, np.random.default_rng(0))
    assert action.shape == (compare.ACTION_SIZE,) and action[0] == -1.0 and abs(action[1]) < 1e-6
    assert action[2] < 0  # flat ground: no jump
    observation[13] = -0.5  # a drop ahead
    assert compare.pilot(observation, 0, np.random.default_rng(0))[2] > 0


def test_percent():
    assert compare.percent(1.0) == "100%"
    assert compare.percent(0.995) == "99.5%"


def test_find_task():
    assert compare.find_task("parkour").name == "parkour.json"
    assert compare.find_task(str(compare.find_task("galaxy"))).stem == "galaxy"
    with pytest.raises(SystemExit):
        compare.find_task("no-such-task")


def test_report(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    directory = tmp_path / "parkour"
    directory.mkdir()
    result = {"success_rate": 0.5, "progress": 0.7, "mean_length": 100.0, "mean_return": 3.0}
    for engine in compare.ALL_ENGINES:
        name = f"{engine}_seed0"
        (directory / f"{name}.json").write_text(json.dumps(
            {"engine": engine, "seed": 0, "timesteps": 100_000, "train_seconds": 60,
             "deterministic": result, "stochastic": result}))
        (directory / f"{name}.csv").write_text(
            "timesteps,return,length,success,progress\n"
            + "".join(f"{step},1,100,{step % 2},0.5\n" for step in range(1, 100_000, 997)))
    compare.main(["report", "--out", str(tmp_path), "--plot", str(tmp_path / "curves.png")])
    assert "| Godot | 0 | 50% |" in capsys.readouterr().out
    assert (tmp_path / "curves.png").stat().st_size > 1000
