"""CPU tests for the ScienceWorld task catalog, reward, and rollout diagnostics."""
import json

import numpy as np
import pytest
import torch

from agent_system.environments.env_package.scienceworld.catalog import balanced_cases, load_catalog, VERSION
from agent_system.environments.env_package.scienceworld.envs import terminal_outcome
from agent_system.environments.env_package.scienceworld.projection import scienceworld_projection
from verl import DataProto
from verl.trainer.ppo.scienceworld_metrics import collect_episodes, summarize_episodes


@pytest.mark.parametrize(("score", "done", "turn", "moves", "expected"), [
    (100, True, 100, 100, (True, True, "success")),
    (25, True, 100, 100, (True, False, "timeout")),
    (99.9, True, 100, 100, (True, False, "timeout")),
    (25, False, 100, 10, (True, False, "timeout")),
    (25, False, 10, 10, (False, False, "running")),
    (-100, True, 10, 10, (True, False, "failure")),
    (25, True, 10, 10, (True, False, "failure")),
])
def test_strict_terminal_reward(score, done, turn, moves, expected):
    assert terminal_outcome(score, done, turn, 100, moves) == expected


def test_scienceworld_action_projection():
    actions, valid = scienceworld_projection([
        "<think>Look.</think><action>look around</action>",
        "Thought: I should inspect the current room.\nAction: look around",
        "<think>Inspect.</think><action>look around</action><action>inventory</action>",
        "<action>open door</action>",
    ])
    assert actions == ["look around", "look around", "", "open door"]
    assert valid == [True, True, False, True]


def test_catalog_is_deterministic_and_disjoint(tmp_path):
    official = {f"task-{i:02}": {"train": list(range(12)), "dev": list(range(12, 20)),
                                 "test": list(range(20, 40))} for i in range(30)}
    train = [{"task_id": i, "task": task, "variation": variation}
             for i, (task, folds) in enumerate(official.items()) for variation in folds["train"]]
    monitor = balanced_cases(official, "dev", 128, 0)
    test = balanced_cases(official, "test", 500, 1)
    assert monitor == balanced_cases(official, "dev", 128, 0)
    assert len({case["task"] for case in monitor}) == 30
    catalog = {"version": VERSION, "simplifications": "", "official_splits": official,
               "train": train, "monitor": monitor, "test": test}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    assert load_catalog(path) == catalog
    catalog["test"][0]["variation"] = 0
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="test task selection"):
        load_catalog(path)


def test_scienceworld_diagnostics_use_real_rows_and_episode_outcomes():
    # Two turns for trajectory a, one for b, plus one padding copy of a.
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(4, 3, dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1],
                                            [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
            "sample_valid_mask": torch.tensor([True, True, True, False]),
        },
        non_tensors={key: np.array(value) for key, value in {
            "traj_uid": ["a", "b", "a", "a"], "uid": ["group"] * 4, "step_id": [1, 0, 0, 1],
            "episode_success": [True, False, True, True],
            "scienceworld_episode_task_score": [1., .25, 1., 1.],
            "scienceworld_episode_task_id": [0, 0, 0, 0],
            "scienceworld_episode_variation": [3, 3, 3, 3],
            "scienceworld_episode_reference_length": [30, 30, 30, 30],
            "scienceworld_episode_termination": [1, 3, 1, 1],
            "rewards": [10., 0., 0., 10.], "is_action_valid": [True, True, False, True],
        }.items()},
    )
    episodes = collect_episodes(batch)
    assert len(episodes) == 2
    assert episodes[0]["response_tokens"] == [2, 1]
    assert episodes[0]["rewards"] == [0., 10.]
    metrics = summarize_episodes(episodes, "episode/scienceworld")
    assert metrics["episode/scienceworld/task_score"] == .625
    assert metrics["episode/scienceworld/timeout_rate"] == .5
    assert metrics["episode/scienceworld/medium_success_rate"] == .5
    assert metrics["episode/scienceworld/response_tokens_per_trajectory/mean"] == 3
    assert metrics["episode/scienceworld/group_reward_variance"] == 25.0
