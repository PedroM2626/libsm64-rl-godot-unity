import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparison"))
import compare
import suite


class TinyBackend:
    num_envs = 8

    def reset(self):
        return np.zeros((8, compare.OBSERVATION_SIZE), dtype=np.float32)

    def step(self, actions):
        assert actions.shape == (8, 5)
        return self.reset(), np.full(8, 10.0), np.ones(8, dtype=bool)

    def close(self):
        pass


def test_checkpoint_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(compare, "make_env", lambda *args: compare.TaskVecEnv(TinyBackend()))
    monkeypatch.setattr(compare, "PPO_SETTINGS", dict(n_steps=4, batch_size=32, n_epochs=1))
    monkeypatch.setattr(compare, "provenance", lambda *args: {})
    cmd = ["train", "--engine", "unity", "--env", "fake", "--out", str(tmp_path),
           "--timesteps", "64", "--checkpoint-interval", "32", "--episodes-per-env", "1"]
    compare.main(cmd)
    folder = tmp_path / "parkour"
    log = folder / "unity_seed0.csv"
    old = log.read_text()
    with pytest.raises(SystemExit):
        compare.main(cmd)
    compare.main(cmd + ["--resume", str(folder / "checkpoints/unity_seed0.zip")])
    data = json.loads((folder / "unity_seed0.json").read_text())
    assert data["initial_steps"] == 32 and data["timesteps"] == 96
    assert data["deterministic"]["progress_histogram"][-1] == 8
    assert len(log.read_text().splitlines()) == 97
    assert any(p.read_text() == old for p in folder.glob("*.bak") if not p.name.endswith(".zip.bak"))
    compare.main(cmd + ["--resume", str(folder / "unity_seed0.zip"), "--total"])
    assert len(log.read_text().splitlines()) == 97


def test_recipe_changes_only_what_ppo_sees(monkeypatch, tmp_path):
    seen = []

    class Recorder(compare.PPO):
        def train(self):
            super().train()
            seen.append((self.rollout_buffer.rewards.copy(), self.ent_coef,
                         self.policy.optimizer.param_groups[0]["lr"]))

    monkeypatch.setattr(compare, "make_env", lambda *args: compare.TaskVecEnv(TinyBackend()))
    monkeypatch.setattr(compare, "PPO_SETTINGS", dict(n_steps=4, batch_size=32, n_epochs=1, learning_rate=0.001, ent_coef=0.01))
    monkeypatch.setattr(compare, "provenance", lambda *args: {})
    monkeypatch.setattr(compare, "algorithm", lambda name: Recorder)
    monkeypatch.setitem(compare.RECIPES, "scaled", dict(anneal=True, reward_scale=0.5, step_reward=-2.0))
    cmd = ["train", "--engine", "native", "--recipe", "scaled", "--out", str(tmp_path),
           "--timesteps", "64", "--episodes-per-env", "1"]
    compare.main(cmd)
    assert all((rewards == 4.0).all() for rewards, _, _ in seen)
    assert [entropy for _, entropy, _ in seen] == pytest.approx([0.01, 0.005])
    assert [rate for _, _, rate in seen] == pytest.approx([0.0005, 0.0])
    data = json.loads((tmp_path / "parkour/native_seed0.json").read_text())
    assert data["recipe"] == "scaled" and data["stochastic"]["mean_return"] == 10.0
    assert {row.split(",")[1] for row in (tmp_path / "parkour/native_seed0.csv").read_text().splitlines()[1:]} == {"10.0"}
    with pytest.raises(SystemExit):
        compare.main(cmd + ["--algorithm", "sac"])


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_process_count(value):
    with pytest.raises(SystemExit) as exc:
        compare.main(["train", "--env", "x", "--engine", "godot", "--processes", value])
    assert exc.value.code == 2


def test_worker_errors():
    import multiprocessing
    a, b = multiprocessing.Pipe()
    with a, b:
        with pytest.raises(TimeoutError):
            compare.receive(a, timeout=0)
        b.send((False, "unavailable"))
        with pytest.raises(RuntimeError, match="unavailable"):
            compare.receive(a)
        b.close()
        with pytest.raises(RuntimeError):
            compare.receive(a)


@pytest.mark.parametrize("other", [{}, {(0, 0): []}, {(0, 0): [(None, float("nan"))]}])
def test_parity_rejects_mismatch(monkeypatch, other):
    def replay(engine, *args):
        return ({(0, 0): [(None, 1)]} if engine == "godot" else other), []
    monkeypatch.setattr(compare, "replay", replay)
    with pytest.raises(SystemExit) as exc:
        compare.main(["check", "--godot", "g", "--unity", "u"])
    assert exc.value.code == 1


def test_stages_and_report(tmp_path):
    task = compare.find_task("parkour")
    steps = suite.phases(task, "curriculum", 2, tmp_path, 10000)
    assert [len(compare.load_task(p)["waypoints"]) for p, _ in steps] == [3, 6, 10]
    randomized = suite.phases(task, "randomized", 2, tmp_path, 10000)
    assert randomized[-1] == (task, 10000)
    assert compare.load_task(randomized[0][0])["waypoint_radius"] != 200
    assert suite.interval([1]) == "—"
    assert suite.interval([0.5] * 5) == "50.0%–50.0%"
    for seed in range(2):
        (tmp_path / f"unity_seed{seed}_to_godot.json").write_text(json.dumps({
            "engine": "godot", "stochastic": {"success_rate": seed}, "deterministic": {"success_rate": 1}}))
    suite.report(tmp_path, tmp_path / "report.md")
    assert "| unity | godot | 2 | 100.0% | 50.0%" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_campaign_grid():
    import campaign
    grid = list(campaign.jobs())
    assert len(grid) == len(set(grid)) == 18
    for task in ("bob", "shapes"):
        assert {job[1] for job in grid if job[0] == task} == set(range(5))


def test_pause_and_recover(monkeypatch, tmp_path):
    monkeypatch.setattr(compare, "make_env", lambda *args: compare.TaskVecEnv(TinyBackend()))
    monkeypatch.setattr(compare, "PPO_SETTINGS", dict(n_steps=4, batch_size=32, n_epochs=1))
    monkeypatch.setattr(compare, "provenance", lambda *args: {})
    pause = tmp_path / "PAUSE"
    pause.touch()
    cmd = ["train", "--env", "fake", "--engine", "godot", "--out", str(tmp_path),
           "--timesteps", "32", "--episodes-per-env", "1", "--pause-file", str(pause)]
    with pytest.raises(SystemExit) as exc:
        compare.main(cmd)
    assert exc.value.code == 75
    checkpoint = tmp_path / "parkour/checkpoints/godot_seed0.zip"
    assert checkpoint.exists()
    pause.unlink()
    compare.main(cmd + ["--resume", str(checkpoint)])
    assert json.loads((tmp_path / "parkour/godot_seed0.json").read_text())["timesteps"] == 32


def test_status_reads_checkpoints_and_counts_only_final_runs(tmp_path):
    import status
    import zipfile

    group = tmp_path / "train/ppo-curriculum-p2"
    (group / "tasks").mkdir(parents=True)
    (group / "tasks/stage.json").write_text("{}")
    for task in ("stage", "parkour"):
        folder = group / task
        (folder / "configs").mkdir(parents=True)
        (folder / "configs/godot_seed0.json").write_text('{"budget": 1000}')
    (group / "stage/godot_seed0.json").write_text("{}")
    (folder / "checkpoints").mkdir()
    with zipfile.ZipFile(folder / "checkpoints/godot_seed0.zip", "w") as archive:
        archive.writestr("data", '{"num_timesteps": 500}')
    trained, evaluated, pending = status.status(tmp_path)
    assert trained == evaluated == 0
    assert len(pending) == 1 and "50.0%" in pending[0]
    (folder / "godot_seed0.json").write_text("{}")
    assert status.status(tmp_path)[:2] == (1, 0)
    transfer = tmp_path / "transfer" / group.name / "parkour"
    transfer.mkdir(parents=True)
    (transfer / "godot_seed0_to_unity.json").write_text("{}")
    assert status.status(tmp_path) == (1, 1, [])


def test_trace_detects_first_different_decision():
    from trace_policy import differences
    original = {"action": np.zeros((4, 2, 5)), "done": np.zeros((4, 2), dtype=bool)}
    peer = {key: data.copy() for key, data in original.items()}
    peer["action"][0, 0, 1] = 1
    peer["action"][1, 1, 0] = 1e-8
    peer["action"][2, 1, 3] = 0.25
    peer["done"][3, 1] = True
    assert list(differences(original, peer, 1, 0.001)) == [("action", 0.25, 2), ("done", 1, 3)]
    assert all(first is None for _, _, first in differences(original, original, 0, 0))
    peer["action"][0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        list(differences(original, peer, 1, 0.001))


def test_parse_cpu_affinity():
    assert compare.parse_cpu_affinity("0xFFFF") == list(range(16))
    assert compare.parse_cpu_affinity("0, 2, 2, 1") == [0, 1, 2]
    for bad in ("", "0x0", "-1", "abc"):
        with pytest.raises(ValueError):
            compare.parse_cpu_affinity(bad)


def test_default_ports_do_not_collide_for_adjacent_seeds():
    for engine in compare.ENGINES:
        used = []
        for seed in range(5):
            base = compare.default_port(engine, seed)
            ports = set(range(base, base + 8))
            assert all(ports.isdisjoint(other) for other in used)
            assert base + 7 < compare.DEFAULT_PORTS[engine] + 50
            used.append(ports)


def test_fast_campaign_gives_simultaneous_jobs_separate_ports(monkeypatch, tmp_path):
    import campaign_fast

    started = []

    def fake_run(cmd):
        started.append((cmd[cmd.index("--engines") + 1], int(cmd[cmd.index("--port") + 1]),
                        int(cmd[cmd.index("--processes") + 1])))
        return type("Result", (), {"returncode": 0})

    monkeypatch.setattr(campaign_fast.subprocess, "run", fake_run)
    total = 0
    for name, jobs, workers, _ in campaign_fast.campaign_phases(3):
        started.clear()
        assert campaign_fast.run_parallel_phase(name, jobs, workers, [], tmp_path, 100, None, tmp_path / "PAUSE")
        assert len(started) == len(jobs)
        total += len(jobs)
        for engine in compare.ENGINES:
            ports = [port + k for e, port, count in started if e == engine for k in range(count)]
            assert len(ports) == len(set(ports))
            assert max(ports) < compare.DEFAULT_PORTS[engine] + 50
    assert total == 36


def test_slow_evaluation_closes_its_player(tmp_path):
    import psutil
    import sys
    import transfer

    note = tmp_path / "pid"
    child = "import time; time.sleep(60)"
    parent = (f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {child!r}]); "
              f"open({str(note)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    with pytest.raises(SystemExit, match="--timeout"):
        transfer.run([sys.executable, "-c", parent], 5)
    pid = int(note.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).wait(5) is not None
    transfer.run([sys.executable, "-c", "pass"], 60)
    with pytest.raises(subprocess.CalledProcessError):
        transfer.run([sys.executable, "-c", "raise SystemExit(3)"], 60)
