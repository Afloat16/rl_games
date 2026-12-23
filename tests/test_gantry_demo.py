"""CPU demonstration for Denys88/rl_games#418. Run pytest -s tests/test_gantry_demo.py."""
import gymnasium as gym
import torch
from rl_games.algos_torch.model_builder import ModelBuilder


class Gantry:
    """Batched one-step inspection task. Select the row and column of a lit bin."""
    action_space = gym.spaces.MultiDiscrete([3, 5])
    observation_space = gym.spaces.Box(0.0, 1.0, (3, 12, 20), dtype="float32")

    def reset(self, repeats):
        self.targets = torch.cartesian_prod(torch.arange(3), torch.arange(5)).repeat(repeats, 1)
        pixels = torch.zeros(len(self.targets), 3, 5)
        pixels[torch.arange(len(pixels)), self.targets[:, 0], self.targets[:, 1]] = 1
        return pixels.repeat_interleave(4, 1).repeat_interleave(4, 2)[:, None].repeat(1, 3, 1, 1)

    def step(self, actions):
        correct = actions.eq(self.targets)
        return correct.float().mean(1), correct.all(1).sum().item()


CONFIG = {
    "model": {"name": "multi_discrete_a2c"},
    "network": {
        "name": "resnet_actor_critic",
        "space": {"multi_discrete": {}},
        "cnn": {"conv_depths": [8], "permute_input": False},
        "mlp": {"units": [64], "activation": "relu", "initializer": {"name": "default"}},
    },
}


def run(seed):
    import copy
    torch.manual_seed(seed)
    env = Gantry()
    model = ModelBuilder().load(copy.deepcopy(CONFIG)).build({
        "actions_num": env.action_space.nvec.tolist(),
        "input_shape": env.observation_space.shape, "num_seqs": 60,
        "value_size": 1, "normalize_value": False, "normalize_input": False,
    })
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    @torch.no_grad()
    def evaluate():
        model.eval()
        obs = env.reset(1)
        logits = model({"obs": obs, "is_train": False})["logits"]
        moves = torch.stack([head.argmax(-1) for head in logits], -1)
        reward, hits = env.step(moves)
        model.train()
        return round(reward.mean().item(), 4), hits

    before = evaluate()
    obs = env.reset(4)
    for _ in range(250):
        with torch.no_grad():
            actions = model({"obs": obs, "is_train": False})["actions"]
            reward, _ = env.step(actions)
        out = model({"obs": obs, "is_train": True, "prev_actions": actions})
        advantage = reward - out["values"].reshape(-1)
        policy = (out["prev_neglogp"] * advantage.detach()).mean()
        loss = policy + 0.5 * advantage.square().mean() - 0.02 * out["entropy"].mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return before, evaluate()


def test_gantry_training(capsys):
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for seed in [7, 17, 37]:
            before, after = run(seed)
            with capsys.disabled():
                print(f"GANTRY seed={seed} before={before} after={after} hits_out_of=15", flush=True)
            assert after[0] > before[0]
    finally:
        torch.set_num_threads(old)
