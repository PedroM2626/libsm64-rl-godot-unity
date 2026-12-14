"""Compare closed-loop PPO decisions with replay of a fixed action sequence."""
import argparse

import numpy as np
import torch

from compare import PPO, find_task, load_task, make_env, positive


def trace(model, task, engine, exe, port, decisions, reference=None):
    env = make_env(engine, exe, task, port, 0, 100)
    rows = []
    try:
        obs = env.reset()
        for i in range(decisions):
            actions = (model.predict(obs, deterministic=True)[0] if reference is None
                       else reference["action"][i])
            new, rewards, dones, _ = env.step(actions)
            rows.append((obs.copy(), actions.copy(), rewards.copy(), dones.copy()))
            obs = new
    finally:
        env.close()
    return dict(zip(("observation", "action", "reward", "done"), map(np.stack, zip(*rows))))


def differences(original, other, slot, tolerance):
    for key, values in original.items():
        diff = np.abs(values[:, slot].astype(float) - other[key][:, slot].astype(float))
        if not np.isfinite(diff).all():
            raise ValueError(f"Nonfinite difference in {key}")
        per_step = diff.reshape(len(diff), -1).max(axis=1)
        indices = np.flatnonzero(per_step > tolerance)
        yield key, per_step.max(), int(indices[0]) if len(indices) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--godot", required=True)
    parser.add_argument("--unity", required=True)
    parser.add_argument("--task", default="galaxy")
    parser.add_argument("--slot", type=int, default=3)
    parser.add_argument("--port", type=positive, default=12250)
    parser.add_argument("--tolerance", type=float, default=0.001)
    args = parser.parse_args()
    task = find_task(args.task)
    data = load_task(task)
    if not 0 <= args.slot < data["agents"]:
        parser.error("Slot outside the agent range")
    torch.set_num_threads(1)
    model = PPO.load(args.checkpoint, device="cpu")
    steps = data["max_decisions"]
    original = trace(model, task, "godot", args.godot, args.port, steps)
    for name, reference in (("closed loop", None), ("fixed inputs", original)):
        other = trace(model, task, "unity", args.unity, args.port, steps, reference)
        print(f"{name}, slot {args.slot}, zero-based decisions")
        for key, maximum, first in differences(original, other, args.slot, args.tolerance):
            print(f"{key}: max={maximum:.8g} first above {args.tolerance}={first}")


if __name__ == "__main__":
    main()
