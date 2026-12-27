"""ScienceWorld simulator workers with strict outcome rewards and fixed task indexes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import ray

from .catalog import close_environment, configure_runtime, load_catalog


def terminal_outcome(score, simulator_done, turn, max_steps, moves):
    """The wrapper counts every agent turn, including free or invalid actions."""
    if score >= 100:
        return True, True, "success"
    if score < 0:
        return True, False, "failure"
    if turn >= max_steps or moves > max_steps:
        return True, False, "timeout"
    if simulator_done:
        return True, False, "failure"
    return False, False, "running"


class ScienceWorldWorker:
    """One Ray actor owns a small shard of independent JVM simulators."""

    def __init__(self, max_steps, simplifications):
        self.env_factory = configure_runtime()
        self.max_steps = max_steps
        self.simplifications = simplifications
        self.envs = []
        self.states = []

    def _observe(self, env, observation, info, case, turn, reason, valid):
        look = info["look"]
        text = observation if observation == look else f"{observation}\n\nCurrent room:\n{look}"
        text += f"\n\nInventory:\n{info['inv']}"
        return text, {
            "task_description": info["taskDesc"],
            "task_id": case["task_id"],
            "task_name": case["task"],
            "variation": case["variation"],
            "reference_length": case.get("reference_length", -1),
            "task_score": float(info["score"]) / 100.0,
            "won": reason == "success",
            "termination_reason": reason,
            "is_action_valid": valid,
            "available_actions": [item for item in env.get_possible_actions() if item != "reset task"],
            "visible_objects": env.get_possible_objects(),
            "turn": turn,
        }

    def reset(self, cases):
        while len(self.envs) < len(cases):
            self.envs.append(self.env_factory(envStepLimit=self.max_steps))
        self.states = []
        observations = []
        for env, case in zip(self.envs, cases):
            env.load(case["task"], case["variation"], self.simplifications)
            observation, info = env.reset()
            text, public = self._observe(env, observation, info, case, 0, "running", True)
            self.states.append({"case": case, "turn": 0, "valid_actions": info["valid"],
                                "observation": text, "info": public, "done": False})
            observations.append((text, public))
        return observations

    def step(self, actions):
        if len(actions) != len(self.states):
            raise ValueError("ScienceWorld actions must match the active shard size")
        results = []
        for env, state, action in zip(self.envs, self.states, actions):
            if state["done"]:
                results.append((state["observation"], 0.0, True, state["info"]))
                continue
            action = action.strip().lower()
            executable = action and action != "reset task"
            numeric_choice = action.isdecimal() and "ambigu" in state["observation"].lower()
            valid = bool(executable and (action in {item.lower() for item in state["valid_actions"]}
                                        or numeric_choice))
            observation, _, simulator_done, info = env.step(action if executable else "invalid action")
            if info["score"] >= 100:
                # The Python API rounds the underlying progress to an integer.
                # Verify a reported full score against the simulator itself.
                info["score"] = 100.0 * float(env.server.getScore())
            state["turn"] += 1
            done, won, reason = terminal_outcome(info["score"], simulator_done, state["turn"],
                                                self.max_steps, info["moves"])
            text, public = self._observe(env, observation, info, state["case"], state["turn"], reason, valid)
            state.update(valid_actions=info["valid"], observation=text, info=public, done=done)
            results.append((text, 10.0 if won else 0.0, done, public))
        return results

    def close(self):
        for env in self.envs:
            close_environment(env)
        self.envs.clear()
        self.states.clear()


class ScienceWorldEnvs:
    def __init__(self, seed, env_num, group_n, catalog_path, split, max_steps, resources_per_worker, envs_per_worker):
        if envs_per_worker < 1:
            raise ValueError("envs_per_worker must be positive")
        self.catalog = load_catalog(catalog_path)
        self.cases = self.catalog[split]
        references_path = Path(catalog_path).with_name("reference_lengths.json")
        if references_path.is_file():
            references = json.loads(references_path.read_text())
            if references["catalog_sha256"] != hashlib.sha256(Path(catalog_path).read_bytes()).hexdigest():
                raise ValueError("ScienceWorld reference lengths do not match the catalog")
            for case in self.cases:
                length = references["lengths"].get(f"{case['task']}:{case['variation']}")
                if length is not None:
                    case["reference_length"] = length
        self.split = split
        self.env_num = env_num
        self.group_n = group_n
        self.num_processes = env_num * group_n
        self._rng = np.random.default_rng(seed)
        self._workers = []
        self._slices = []
        self._active = 0
        self._initialized = False
        worker = ray.remote(ScienceWorldWorker)
        for start in range(0, self.num_processes, envs_per_worker):
            stop = min(start + envs_per_worker, self.num_processes)
            resources = {key: value * (stop - start) for key, value in resources_per_worker.items()}
            self._workers.append(worker.options(**resources).remote(max_steps, self.catalog["simplifications"]))
            self._slices.append(slice(start, stop))

    def reset(self, task_indices=None):
        if task_indices is None:
            if self.split != "train":
                raise ValueError("ScienceWorld evaluation requires fixed task indices")
            task_indices = self._rng.choice(len(self.cases), self.env_num, replace=False).tolist()
        elif self.split == "train":
            raise ValueError("ScienceWorld train data uses sampled simulator slots")
        if not 0 < len(task_indices) <= self.env_num or any(
            not 0 <= int(index) < len(self.cases) for index in task_indices
        ):
            raise ValueError("ScienceWorld task indices are outside the active split")
        cases = [self.cases[int(index)] for index in task_indices for _ in range(self.group_n)]
        self._active = len(cases)
        pending, results = [], []
        for worker, shard in zip(self._workers, self._slices):
            if shard.start >= self._active:
                break
            pending.append(worker.reset.remote(cases[shard]))
            if not self._initialized and len(pending) == 2:
                results.extend(item for group in ray.get(pending) for item in group)
                pending = []
        if pending:
            results.extend(item for group in ray.get(pending) for item in group)
        self._initialized = True
        observations, infos = zip(*results)
        return list(observations), list(infos)

    def step(self, actions):
        if len(actions) != self._active:
            raise ValueError("ScienceWorld actions must match active environment count")
        futures = [worker.step.remote(actions[shard]) for worker, shard in zip(self._workers, self._slices)
                   if shard.start < self._active]
        results = [item for group in ray.get(futures) for item in group]
        return tuple(map(list, zip(*results)))

    def close(self):
        try:
            ray.get([worker.close.remote() for worker in self._workers])
        finally:
            for worker in self._workers:
                ray.kill(worker)


def build_scienceworld_envs(seed, env_num, group_n, config, split, resources_per_worker):
    return ScienceWorldEnvs(seed, env_num, group_n, config.scienceworld.catalog_path, split,
                            config.max_steps, resources_per_worker, config.scienceworld.envs_per_worker)
