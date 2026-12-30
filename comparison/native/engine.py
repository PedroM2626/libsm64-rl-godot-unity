"""The comparison task without a game engine. Build it with

  cargo build --release --manifest-path comparison/native/Cargo.toml

NativeBackend has the interface of GodotBackend and UnityBackend in compare.py.
"""
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OBSERVATION_SIZE = 24
ACTION_SIZE = 5
SM64_FUNCTIONS = ("sm64_global_init", "sm64_global_terminate", "sm64_static_surfaces_load",
                  "sm64_mario_create", "sm64_mario_tick", "sm64_mario_delete", "sm64_set_mario_position",
                  "sm64_set_mario_faceangle", "sm64_set_mario_velocity", "sm64_set_mario_forward_velocity",
                  "sm64_surface_object_create", "sm64_surface_object_delete")
SHAPES = ("sphere", "box", "torus", "hollow")


def library_path():
    name = {"win32": "mario_native.dll", "darwin": "libmario_native.dylib"}.get(sys.platform, "libmario_native.so")
    return HERE / "target" / "release" / name


def sm64_path():
    """The meshless libsm64 of build_sm64.py or, without it, the one of the Godot project."""
    name = "sm64.dll" if sys.platform == "win32" else "libsm64.so"
    meshless = HERE / "build" / name
    if meshless.is_file():
        return meshless
    return ROOT / "godot" / "addons" / "libsm64_godot" / "extension" / "bin" / name


class _Sm64(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in SM64_FUNCTIONS]


class _Task(ctypes.Structure):
    _fields_ = ([(name, ctypes.c_uint32) for name in (
                    "agents", "ticks_per_decision", "max_decisions", "waypoint_count",
                    "planet_count", "triangle_count", "ground_count", "mesh")]
                + [("spawn", ctypes.c_float * 3)]
                + [(name, ctypes.c_float) for name in (
                    "waypoint_radius", "fall_below", "progress", "step", "waypoint", "goal", "fall")])


class _Planet(ctypes.Structure):
    _fields_ = [("shape", ctypes.c_uint32), ("center", ctypes.c_float * 3), ("size", ctypes.c_float * 3),
                ("strength", ctypes.c_float), ("inner_strength", ctypes.c_float), ("falloff", ctypes.c_float)]


def _planet(data):
    shape = data.get("shape", "sphere")
    if shape not in SHAPES:
        raise ValueError(f"Unknown planet shape {shape}")
    size = {"sphere": lambda: (data["radius"], 0, 0),
            "box": lambda: tuple(side / 2 for side in data["size"]),
            "torus": lambda: (data["major"], data["minor"], 0),
            "hollow": lambda: (data["radius"], data["inner"], data.get("opening", 40))}[shape]()
    strength = data.get("strength", 1)
    return _Planet(SHAPES.index(shape), tuple(data["center"]), size, strength,
                   data.get("inner_strength", strength), data.get("falloff", 0))


def _outward(a, b, c, normal):
    """The triangle, wound so that it faces the normal."""
    return [a, c, b] if np.dot(np.cross(b - a, c - a), normal) < 0 else [a, b, c]


def static_triangles(data):
    """(triangles, surface types, how many of them are not the death floor)."""
    triangles, kinds = [], []
    for box in data.get("boxes") or []:
        center, half = np.array(box["center"], float), np.array(box["size"], float) / 2
        for axis in range(3):
            first, second = np.zeros(3), np.zeros(3)
            first[(axis + 1) % 3] = half[(axis + 1) % 3]
            second[(axis + 2) % 3] = half[(axis + 2) % 3]
            for side in (-1.0, 1.0):
                normal = np.zeros(3)
                normal[axis] = side
                middle = center + normal * half
                a, b = middle - first - second, middle + first - second
                c, d = middle + first + second, middle - first + second
                triangles += [_outward(a, b, c, normal), _outward(a, c, d, normal)]
                kinds += [0, 0]
    if data.get("surfaces"):
        vertices = np.array(data["vertices"], float).reshape(-1, 3)
        triangles += list(vertices[np.array(data["triangles"]).reshape(-1, 3)])
        kinds += data["surfaces"]
    ground = len(kinds)
    height = data["death_floor"]
    if height > -100000:
        # libsm64 treats the space outside its surfaces as a wall, so without a floor far
        # below, Mario cannot fall off a platform.
        points = np.array([data["spawn"], *np.reshape(triangles, (-1, 3))], float)
        (x0, _, z0), (x1, _, z1) = points.min(axis=0) - 3000, points.max(axis=0) + 3000
        a, b, c, d = (np.array(p, float) for p in
                      ((x0, height, z0), (x1, height, z0), (x1, height, z1), (x0, height, z1)))
        up = np.array([0.0, 1.0, 0.0])
        triangles += [_outward(a, b, c, up), _outward(a, c, d, up)]
        kinds += [0, 0]
    return np.array(triangles, np.float32).reshape(-1, 9), np.array(kinds, np.int16), ground


class NativeBackend:
    """All the Marios of a task in this process. libsm64 allows one instance per process."""

    def __init__(self, exe, task, port=None, seed=0, speedup=None, rom=None, sm64=None):
        # Port, seed and speedup belong to the players of the other engines. The task itself
        # has no randomness, and here nothing waits for a clock.
        self._env = None
        data = json.loads(Path(task).read_text(encoding="utf-8"))
        planets = [_planet(planet) for planet in data.get("planets") or []]
        planets = (_Planet * len(planets))(*planets)
        exe = Path(exe or library_path())
        if not exe.is_file():
            raise FileNotFoundError(f"Missing {exe}. Run cargo build --release in {HERE}")
        rom = Path(rom or ROOT / "godot" / "baserom.us.z64").read_bytes()
        self._sm64 = ctypes.CDLL(str(sm64 or sm64_path()))
        self._library = library = ctypes.CDLL(str(exe))
        pointer = ctypes.c_void_p
        library.native_create.argtypes = [pointer, ctypes.c_char_p, ctypes.c_size_t] + [pointer] * 5
        library.native_create.restype = pointer
        library.native_reset.argtypes = [pointer] * 2
        library.native_step.argtypes = [pointer] * 5
        library.native_destroy.argtypes = [pointer]
        library.native_destroy.restype = None

        triangles, kinds, ground = static_triangles(data)
        waypoints = np.array([w["p"] for w in data["waypoints"]], np.float32)
        functions = _Sm64(*(ctypes.cast(getattr(self._sm64, name), pointer).value for name in SM64_FUNCTIONS))
        settings = _Task(data["agents"], data["ticks_per_decision"], data["max_decisions"], len(waypoints),
                         len(planets), len(kinds), ground, not hasattr(self._sm64, "sm64_mesh_is_optional"), tuple(data["spawn"]), data["waypoint_radius"], data["fall_below"],
                         *(data["rewards"][name] for name in ("progress", "step", "waypoint", "goal", "fall")))
        self.num_envs = data["agents"]
        self._env = library.native_create(ctypes.byref(functions), rom, len(rom), ctypes.byref(settings),
                                          waypoints.ctypes.data, triangles.ctypes.data, kinds.ctypes.data, planets)
        if not self._env:
            raise RuntimeError("Invalid task, or this process already has a native environment")
        self._ready = False

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError("There is no floor under the spawn of the task")

    def reset(self):
        observations = np.empty((self.num_envs, OBSERVATION_SIZE), np.float32)
        self._check(self._library.native_reset(self._env, observations.ctypes.data))
        self._ready = True
        return observations

    def step(self, actions):
        if not self._ready:
            raise RuntimeError("Call reset first")
        actions = np.ascontiguousarray(actions, np.float32)
        if actions.shape != (self.num_envs, ACTION_SIZE):
            raise ValueError(f"Expected actions of shape {(self.num_envs, ACTION_SIZE)}, got {actions.shape}")
        observations = np.empty((self.num_envs, OBSERVATION_SIZE), np.float32)
        rewards = np.empty(self.num_envs, np.float32)
        dones = np.empty(self.num_envs, np.bool_)
        self._check(self._library.native_step(self._env, actions.ctypes.data, observations.ctypes.data,
                                              rewards.ctypes.data, dones.ctypes.data))
        return observations, rewards, dones

    def close(self):
        if self._env:
            self._library.native_destroy(self._env)
            self._env = None
