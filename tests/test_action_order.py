"""A policy outputs one value per action, in the order of the action space.

gymnasium 1.0 (pinned in godot/requirements.txt) sorts the keys of a Dict space, and the
ONNX runner inside Godot follows the dictionary of `get_action_space()`. They only agree if
the keys are written in alphabetical order, so a model trained through the Python bridge
does the same thing in the engine.
"""

import pathlib
import re

import pytest

GODOT = pathlib.Path(__file__).resolve().parent.parent / "godot"
SCRIPTS = [path for path in sorted(GODOT.rglob("*.gd"))
           if ".godot" not in path.parts and "addons" not in path.parts
           and "func get_action_space" in path.read_text(encoding="utf-8")]


def test_there_are_agents():
    assert SCRIPTS


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.stem)
def test_action_keys_are_in_alphabetical_order(path):
    text = path.read_text(encoding="utf-8")
    body = text.split("func get_action_space", 1)[1]
    body = re.split(r"\n(?:func|static func|class|var) ", body, maxsplit=1)[0]
    keys = re.findall(r'"(\w+)":\s*\{', body)
    assert keys, "no actions found"
    assert keys == sorted(keys)
