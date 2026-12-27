"""Exact per-trajectory ScienceWorld diagnostics from real rollout rows."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def collect_episodes(batch):
    if "scienceworld_episode_task_score" not in batch.non_tensor_batch:
        return []
    valid = batch.batch.get("sample_valid_mask")
    indices = range(len(batch)) if valid is None else valid.nonzero(as_tuple=True)[0].tolist()
    responses = batch.batch["responses"].size(-1)
    mask = batch.batch["attention_mask"]
    prompt_lengths = mask[:, :-responses].sum(-1).cpu().tolist()
    response_lengths = mask[:, -responses:].sum(-1).cpu().tolist()
    values = batch.non_tensor_batch
    grouped = defaultdict(list)
    for row in indices:
        grouped[str(values["traj_uid"][row])].append(row)
    episodes = []
    for uid, rows in grouped.items():
        rows.sort(key=lambda row: int(values["step_id"][row]))
        first = rows[0]
        def episode_field(name):
            return values[f"scienceworld_episode_{name}"][first]
        episodes.append({
            "traj_uid": uid,
            "group_uid": str(values["uid"][first]),
            "task_id": int(episode_field("task_id")),
            "variation": int(episode_field("variation")),
            "reference_length": int(episode_field("reference_length")),
            "score": float(episode_field("task_score")),
            "success": bool(values["episode_success"][first]),
            "termination": {0: "running", 1: "success", 2: "failure", 3: "timeout"}[int(episode_field("termination"))],
            "turns": len(rows),
            "turn_indices": [int(values["step_id"][row]) for row in rows],
            "prompt_tokens": [prompt_lengths[row] for row in rows],
            "response_tokens": [response_lengths[row] for row in rows],
            "rewards": [float(np.asarray(values["rewards"][row]).reshape(-1)[0]) for row in rows],
            "valid_actions": [bool(values["is_action_valid"][row]) for row in rows],
        })
    return episodes


def summarize_episodes(episodes, prefix):
    if not episodes:
        return {}
    metrics = {
        f"{prefix}/task_score": float(np.mean([row["score"] for row in episodes])),
        f"{prefix}/timeout_rate": float(np.mean([row["termination"] == "timeout" for row in episodes])),
    }
    lengths = {
        "turns": [row["turns"] for row in episodes],
        "response_tokens_per_turn": [n for row in episodes for n in row["response_tokens"]],
        "response_tokens_per_trajectory": [sum(row["response_tokens"]) for row in episodes],
    }
    for name, data in lengths.items():
        metrics[f"{prefix}/{name}/mean"] = float(np.mean(data))
        metrics[f"{prefix}/{name}/std"] = float(np.std(data))
        for q in (10, 50, 90, 95):
            metrics[f"{prefix}/{name}/p{q}"] = float(np.percentile(data, q))
    for label, success in (("successful", True), ("failed", False)):
        subset = [row for row in episodes if row["success"] == success]
        if subset:
            metrics[f"{prefix}/{label}/turns_mean"] = float(np.mean([row["turns"] for row in subset]))
            metrics[f"{prefix}/{label}/response_tokens_mean"] = float(np.mean([sum(row["response_tokens"]) for row in subset]))
    by_task, by_length, by_group = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in episodes:
        by_task[row["task_id"]].append(row["success"])
        length = row["reference_length"]
        if length >= 0:
            label = "short" if length <= 20 else "medium" if length <= 50 else "long"
            by_length[label].append(row["success"])
        by_group[row["group_uid"]].append(row["success"])
    for task_id, outcomes in by_task.items():
        metrics[f"{prefix}/task{task_id}_success_rate"] = float(np.mean(outcomes))
    for label, outcomes in by_length.items():
        metrics[f"{prefix}/{label}_success_rate"] = float(np.mean(outcomes))
        metrics[f"{prefix}/{label}_cases"] = len(outcomes)
    variances = [np.var(group) for group in by_group.values() if len(group) > 1]
    if variances and prefix.startswith("episode/"):
        metrics[f"{prefix}/group_reward_variance"] = float(np.mean(variances)) * 100.0
        metrics[f"{prefix}/nonzero_advantage_group_ratio"] = float(np.mean(np.asarray(variances) > 0))
    return metrics


def write_episodes(path, episodes, step, phase):
    if path and episodes:
        with Path(path).open("a") as output:
            for row in episodes:
                output.write(json.dumps({"step": step, "phase": phase, **row}, allow_nan=False) + "\n")
