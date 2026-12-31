"""The native engine (comparison/native). The live tests need its library and the ROM."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "comparison"))
from native.engine import NativeBackend, library_path, static_triangles  # noqa: E402

TASKS = ROOT / "comparison" / "tasks"
PARKOUR = TASKS / "parkour.json"


def test_static_triangles():
    data = json.loads(PARKOUR.read_text(encoding="utf-8"))
    triangles, kinds, ground = static_triangles(data)
    assert triangles.shape == (12 * len(data["boxes"]) + 2, 9)
    assert len(kinds) == len(triangles) == ground + 2
    corners = triangles.reshape(-1, 3, 3)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for i, box in enumerate(data["boxes"]):
        own = corners[12 * i:12 * i + 12]
        assert np.allclose(own.min(axis=(0, 1)), np.array(box["center"]) - np.array(box["size"]) / 2)
        assert np.allclose(own.max(axis=(0, 1)), np.array(box["center"]) + np.array(box["size"]) / 2)
        outward = own.mean(axis=1) - box["center"]
        assert ((normals[12 * i:12 * i + 12] * outward).sum(axis=1) > 0).all()
    assert (corners[ground:, :, 1] == data["death_floor"]).all() and (normals[ground:, 1] > 0).all()


needs_build = pytest.mark.skipif(
    not library_path().is_file() or not (ROOT / "godot" / "baserom.us.z64").is_file(),
    reason="needs the native library (cargo build) and the ROM")


def test_unknown_shape_is_rejected(tmp_path):
    data = json.loads((TASKS / "galaxy.json").read_text(encoding="utf-8"))
    data["planets"][0]["shape"] = "cone"
    task = tmp_path / "cone.json"
    task.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cone"):
        NativeBackend(None, task)


@pytest.fixture
def env(request):
    backend = NativeBackend(None, TASKS / f"{getattr(request, 'param', 'parkour')}.json")
    yield backend
    backend.close()


@needs_build
@pytest.mark.parametrize("env", ["parkour", "galaxy", "shapes"], indirect=True)
def test_episodes_repeat(env):
    actions = np.random.default_rng(0).uniform(-1, 1, (800, env.num_envs, 5)).astype(np.float32)
    runs = []
    for _ in range(2):
        first = env.reset()
        steps = [env.step(action) for action in actions]
        assert np.isfinite(first).all() and all(np.isfinite(s[0]).all() for s in steps)
        ended = [(o[i], first[i]) for o, _, dones in steps for i in np.flatnonzero(dones)]
        assert ended and all(np.array_equal(a, b) for a, b in ended)
        runs.append([np.concatenate([c.ravel() for c in s]) for s in steps])
    assert np.array_equal(*runs)


@needs_build
def test_bad_use_is_reported(env):
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros((env.num_envs, 5)))
    with pytest.raises(RuntimeError, match="already"):
        NativeBackend(None, PARKOUR)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.zeros((1, 5)))


def test_only_native_needs_no_player():
    compare = pytest.importorskip("compare")
    assert compare.player_of("native", None) == library_path()
    with pytest.raises(ValueError, match="godot"):
        compare.player_of("godot", None)
    with pytest.raises(SystemExit):
        compare.main(["train", "--engine", "godot"])


@needs_build
def test_training_does_not_depend_on_the_processes(tmp_path):
    compare = pytest.importorskip("compare")
    results = []
    for processes in ("1", "2"):
        out = tmp_path / processes
        compare.main(["train", "--engine", "native", "--timesteps", "4096", "--processes", processes,
                      "--episodes-per-env", "1", "--out", str(out)])
        summary = json.loads((out / "parkour/native_seed0.json").read_text(encoding="utf-8"))
        assert summary["engine"] == "native" and summary["timesteps"] == 4096
        results.append((summary["deterministic"], summary["stochastic"], (out / "parkour/native_seed0.csv").read_text()))
    assert results[0] == results[1]
    compare.main(["eval", str(tmp_path / "1/parkour/native_seed0.zip"), "--engine", "native",
                  "--episodes-per-env", "1", "--output", str(tmp_path / "again.json")])
    again = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert again["deterministic"] == results[0][0]
