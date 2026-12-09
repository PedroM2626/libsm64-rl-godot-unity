"""The comparison task must stay the same in both engines.

The physics itself needs the game ROM and both engines, so it is checked by hand with
`comparison/compare.py check`. What runs here needs neither.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
GDSCRIPT = ROOT / "godot/rl_compare"
CSHARP = ROOT / "unity/Assets/ParkourRL/Scripts/Compare"
PLUGINS = ROOT / "unity/Assets/libsm64-unity/Plugins"
TASKS = sorted((ROOT / "comparison/tasks").glob("*.json"))


def number(text, pattern):
    found = re.search(pattern, text)
    assert found, pattern
    return float(found.group(1))


@pytest.mark.parametrize("gd, cs", [
    ("OBSERVATION_SIZE", "ObservationSize"), ("ACTION_SIZE", "ActionSize"),
    ("PLANET_VIEW", "PlanetView"), ("PLANET_NEAR", "PlanetNear"), ("LOST_DISTANCE", "LostDistance"),
    ("PLANET_SUBDIVISIONS", "PlanetSubdivisions"), ("GRID_CELL", "GridCell"), ("PROBE_HEIGHT", "ProbeHeight"),
])
def test_task_constants(gd, cs):
    gdscript = (GDSCRIPT / "compare_task.gd").read_text(encoding="utf-8")
    csharp = (CSHARP / "CompareTask.cs").read_text(encoding="utf-8")
    assert number(gdscript, rf"const {gd} := ([\d.]+)") == number(csharp, rf"\b{cs} = ([\d.]+)f?;")


def test_probes():
    gdscript = (GDSCRIPT / "compare_task.gd").read_text(encoding="utf-8")
    csharp = (CSHARP / "CompareTask.cs").read_text(encoding="utf-8")
    gd = re.search(r"const PROBES := \[(.*?)\n\]", gdscript, re.S).group(1)
    cs = re.search(r"Probes =\s*\{(.*?)\n        \};", csharp, re.S).group(1)
    pairs = lambda text, pattern: [(float(a), float(b)) for a, b in re.findall(pattern, text)]
    assert pairs(gd, r"\[(-?[\d.]+), (-?[\d.]+)\]") == pairs(cs, r"Vector2\((-?\d+), (-?\d+)\)")


def test_trainer_agrees_with_the_engines():
    trainer = (ROOT / "comparison/compare.py").read_text(encoding="utf-8")
    gdscript = (GDSCRIPT / "compare_task.gd").read_text(encoding="utf-8")
    for name in ("OBSERVATION_SIZE", "ACTION_SIZE"):
        assert number(trainer, rf"\n{name} = (\d+)") == number(gdscript, rf"const {name} := (\d+)")


@pytest.mark.parametrize("library", ["sm64.dll", "libsm64.so"])
def test_unity_library_has_every_function_the_wrapper_calls(library):
    wrapper = (ROOT / "unity/Assets/libsm64-unity/Runtime/Interop.cs").read_text(encoding="utf-8")
    functions = re.findall(r"static extern [\w\[\]]+ (sm64_\w+)", wrapper)
    assert functions
    binary = (PLUGINS / library).read_bytes()
    assert [name for name in functions if name.encode() + b"\0" not in binary] == []


def states(task, count=300):
    """Mario states around the course, some of them off it."""
    rng = np.random.default_rng(0)
    waypoints = [w["p"] for w in task["waypoints"]]
    for i in range(count):
        index = int(rng.integers(len(waypoints)))
        frame = rng.normal(size=4) if task.get("planets") else np.array([0.0, 0.0, 0.0, 1.0])
        yield {
            "position": (np.array(waypoints[index]) + rng.uniform(-500, 500, 3)).round(3).tolist(),
            "frame": (frame / np.linalg.norm(frame)).tolist(),
            "velocity": rng.uniform(-200, 200, 3).round(3).tolist(),
            "face_angle": float(rng.uniform(-np.pi, np.pi)),
            "on_ground": bool(i % 2),
            "waypoint": index,
        }


def run(command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    godot = os.environ.get("GODOT") or shutil.which("godot")
    dotnet = shutil.which("dotnet")
    if not godot or not dotnet:
        # CI sets both: there, a missing tool must not pass as a skip.
        assert not os.environ.get("CI"), "Godot or dotnet is missing"
        pytest.skip("needs Godot (set GODOT) and the .NET SDK")
    build = tmp_path_factory.mktemp("parity")
    run([dotnet, "build", str(ROOT / "tests/parity/Parity.csproj"), "-o", str(build / "bin"),
         f"-p:BaseIntermediateOutputPath={build / 'obj'}{os.sep}", "--nologo"])
    return godot, [dotnet, str(build / "bin/Parity.dll")]


@pytest.mark.parametrize("path", TASKS, ids=lambda p: p.stem)
def test_both_engines_compute_the_same(tools, tmp_path, path):
    godot, csharp = tools
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(list(states(json.loads(path.read_text(encoding="utf-8"))))))
    run([godot, "--headless", "--path", str(ROOT / "godot"), "--script", str(ROOT / "tests/parity/dump.gd"),
         "--", str(path), str(cases), str(tmp_path / "godot.json")])
    run([*csharp, str(path), str(cases), str(tmp_path / "unity.json")])
    a, b = (json.loads((tmp_path / f"{engine}.json").read_text()) for engine in ("godot", "unity"))

    assert a["triangles"] == pytest.approx(b["triangles"], abs=1e-3)
    assert len(a["planets"]) == len(b["planets"])
    for one, other in zip(a["planets"], b["planets"]):
        assert one == other
    for number_, (one, other) in enumerate(zip(a["cases"], b["cases"])):
        assert one["lost"] == other["lost"], number_
        assert one["up"] == pytest.approx(other["up"], abs=1e-5), number_
        assert one["observation"] == pytest.approx(other["observation"], abs=1e-4), number_
