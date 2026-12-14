"""Exercise Unity trainers on CPU without starting the editor."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "unity"))
torch = pytest.importorskip("torch")
import train_dreamer as dreamer
import train_competitive_sb3 as competitive


def test_dreamer_learns_and_restores(tmp_path):
    buffer = dreamer.ReplayBuffer(64, 4)
    for t in range(8):
        for agent in range(2):
            buffer.add(agent, np.full(47, agent), np.zeros(5), float(t == 3), t % 4 == 0, t % 4 == 3)
    batch = buffer.sample(4, "cpu")
    assert (batch[0][:, :1] == batch[0]).all()
    model = dreamer.DreamerAgent()
    before = next(model.actor.parameters()).detach().clone()
    metrics, h, z = model.train_world_model(*batch)
    metrics.update(model.train_behavior(h, z, 3))
    assert all(np.isfinite(v) for v in metrics.values())
    assert not torch.equal(before, next(model.actor.parameters()))
    model.save(tmp_path / "agent.pt")
    restored = dreamer.DreamerAgent()
    restored.load(tmp_path / "agent.pt")
    for p, q in zip(model.actor.parameters(), restored.actor.parameters(), strict=True):
        assert torch.equal(p, q)


def test_competitive_networks():
    for cls in (competitive.PPO, competitive.SAC, competitive.DQN):
        env = competitive.CompetitiveParkourEnv(is_dqn=cls == competitive.DQN)
        kwargs = {} if cls == competitive.PPO else {"buffer_size": 32}
        model = cls("MlpPolicy", env, device="cpu", **kwargs)
        action, _ = model.predict(np.zeros(42, dtype=np.float32))
        assert env.action_space.contains(action)


def test_unity_action_conversion():
    pytest.importorskip("mlagents_envs")
    actions = [competitive.convert_dqn_action(i) for i in range(18)]
    assert len({(*a.continuous[0], *a.discrete[0]) for a in actions}) == 18
    box = competitive.convert_box_action([2, -3, .5, 0, -1])
    assert box.continuous.tolist() == [[1, -1]]
    assert box.discrete.tolist() == [[1, 0, 0]]
    assert dreamer.to_action_tuple([[0, 0, 0, 1, 0]]).discrete.tolist() == [[0, 1, 0]]
