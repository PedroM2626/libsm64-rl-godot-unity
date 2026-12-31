"""Inspect the last decisions of each slot's first deterministic episode."""
import argparse

import numpy as np
import torch

from compare import ALL_ENGINES, SUCCESS_REWARD, algorithm, find_task, load_task, make_env, positive


def describe(trace, window):
    obs, action = map(np.asarray, zip(*trace[-window:]))
    distances = np.linalg.norm(obs[:, :3], axis=1) * 20
    speed = np.linalg.norm(obs[:, 6:9], axis=1) * 2
    return (f"progress={obs[-1, -1]:.1%} target={distances.min():.2f}..{distances.max():.2f}m "
            f"mean_motion={speed.mean():.3f}m/decision ground={obs[:, 12].mean():.0%} "
            f"jump_held={(action[:, 2] > 0).mean():.0%} "
            f"jump_presses={np.count_nonzero((action[1:, 2] > 0) & (action[:-1, 2] <= 0))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--task", default="parkour")
    parser.add_argument("--env", help="Player of Godot or Unity")
    parser.add_argument("--engine", choices=ALL_ENGINES, required=True)
    parser.add_argument("--algorithm", choices=["ppo", "sac", "recurrent"], default="ppo")
    parser.add_argument("--window", type=positive, default=100)
    parser.add_argument("--port", type=positive, default=12100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    task = find_task(args.task)
    limit = load_task(task)["max_decisions"]
    model = algorithm(args.algorithm).load(args.checkpoint, device="cpu")
    env = make_env(args.engine, args.env, task, args.port, 0, 100)
    try:
        obs = env.reset()
        traces = {i: [] for i in range(env.num_envs)}
        starts = np.ones(env.num_envs, dtype=bool)
        state = None
        for step in range(1, limit + 1):
            actions, state = model.predict(obs, state=state, episode_start=starts, deterministic=True)
            for slot, trace in traces.items():
                trace.append((obs[slot].copy(), actions[slot].copy()))
            obs, rewards, starts, _ = env.step(actions)
            for slot in list(traces):
                if starts[slot]:
                    outcome = "goal" if rewards[slot] > SUCCESS_REWARD else "limit" if step == limit else "lost"
                    print(f"slot={slot} decisions={step} end={outcome}", describe(traces.pop(slot), args.window))
            if not traces:
                return
        raise RuntimeError(f"Unfinished slots at the task limit: {list(traces)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
