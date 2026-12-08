from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.utils.framework import try_import_torch

torch, nn = try_import_torch()


class CentralCriticModel(TorchModelV2, nn.Module):
    """MAPPO-style central critic using global state for value and local obs for policy."""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # RLlib flattens Dict spaces into Box spaces by default, but attaches the original space
        orig_space = getattr(obs_space, "original_space", obs_space)

        if "obs" not in orig_space.spaces or "state" not in orig_space.spaces:
            raise ValueError("Expected Dict obs space with 'obs' and 'state' keys")

        obs_size = orig_space.spaces["obs"].shape[0]  # 64 with 4 enemy and 2 ally slots
        state_size = orig_space.spaces["state"].shape[0]  # 54 with 6 agents
        self._obs_size = obs_size
        self._state_size = state_size

        self.policy_model = FullyConnectedNetwork(
            orig_space.spaces["obs"], action_space, num_outputs, model_config, name + "_policy"
        )
        
        # The value model outputs a single scalar (1). It cannot use free_log_std=True
        # because free_log_std requires num_outputs to be divisible by 2.
        value_model_config = model_config.copy()
        value_model_config["free_log_std"] = False
        
        self.value_model = FullyConnectedNetwork(
            orig_space.spaces["state"], action_space, 1, value_model_config, name + "_value"
        )
        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        obs_raw = input_dict["obs"]

        # Determine if obs is a dict (unprocessed) or flat tensor (preprocessed)
        if isinstance(obs_raw, dict):
            obs_tensor = obs_raw["obs"]
            state_tensor = obs_raw["state"]
        else:
            # RLlib preprocessed the Dict obs into a flat tensor: [obs | state]
            obs_tensor = obs_raw[:, :self._obs_size]
            state_tensor = obs_raw[:, self._obs_size:self._obs_size + self._state_size]

        # FullyConnectedNetwork.forward() reads input_dict["obs_flat"],
        # so we must set it explicitly to the correct sub-observation.
        policy_in = {"obs": obs_tensor, "obs_flat": obs_tensor}
        value_in = {"obs": state_tensor, "obs_flat": state_tensor}

        policy_out, _ = self.policy_model(policy_in, state, seq_lens)
        value_out, _ = self.value_model(value_in, state, seq_lens)

        self._value_out = value_out.squeeze(1)
        return policy_out, state

    def value_function(self):
        return self._value_out
