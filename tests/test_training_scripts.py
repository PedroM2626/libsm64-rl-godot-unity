"""The training scripts must at least start."""

import importlib.util
import pathlib
import py_compile
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = sorted(path for folder in ("comparison", "godot/rl_common", "godot/rl_parkour", "godot/rl_chase",
                                     "godot/rl_brawl", "unity", "unity/benchmarks")
                 for path in (ROOT / folder).glob("*.py"))
# Their requirements are those of godot/requirements.txt. Unity defers ML-Agents imports until after parsing.
RUNNABLE = ["comparison/compare.py", "comparison/import_level.py", "godot/rl_parkour/train.py",
            "godot/rl_chase/train.py", "godot/rl_brawl/train.py", "unity/train_dreamer.py",
            "unity/train_competitive_sb3.py", "comparison/suite.py", "comparison/transfer.py",
            "comparison/campaign.py", "comparison/diagnose.py"]


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_compiles(path, tmp_path):
    py_compile.compile(str(path), cfile=str(tmp_path / "compiled"), doraise=True)


@pytest.mark.parametrize("script", RUNNABLE)
def test_help(script):
    if script.startswith("godot/") and importlib.util.find_spec("godot_rl") is None:
        pytest.skip("needs godot/requirements.txt")
    done = subprocess.run([sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    assert "usage" in done.stdout.lower()
