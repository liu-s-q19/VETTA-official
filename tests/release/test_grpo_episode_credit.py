import numpy as np
import torch

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def test_grpo_compares_complete_episodes_and_ignores_padding():
    # One success receives its reward on the last turn; both of its turns
    # must receive the same positive credit. The padded copy must not count.
    rewards = torch.tensor([[0.0, 0.0], [0.0, 10.0], [0.0, 0.0], [0.0, 10.0]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    advantages, returns = compute_grpo_outcome_advantage(
        rewards, mask,
        index=np.array(["task", "task", "task", "task"]),
        traj_index=np.array(["success", "success", "failure", "success"]),
        sample_valid_mask=torch.tensor([True, True, True, False]),
    )
    expected = torch.tensor([[0.707106, 0.707106], [0.707106, 0.707106], [-0.707106, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(advantages, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(returns, expected, atol=1e-5, rtol=0)


def test_grpo_equal_episode_returns_have_zero_advantage():
    rewards = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    advantages, _ = compute_grpo_outcome_advantage(
        rewards, torch.ones_like(rewards),
        index=np.array(["task", "task"]),
        traj_index=np.array(["a", "b"]),
    )
    assert torch.count_nonzero(advantages) == 0
