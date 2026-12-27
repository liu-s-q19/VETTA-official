"""CPU-only reset/step checks; these are not policy evaluations."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def alfworld_check():
    from agent_system.environments.env_package.alfworld.envs import AlfworldWorker, load_config_file
    from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

    config = load_config_file(ROOT / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml")
    base = get_environment("AlfredTWEnv")(config, train_eval="eval_in_distribution")
    if len(base.game_files) != 140:
        raise ValueError(f"Expected 140 valid_seen gamefiles, got {len(base.game_files)}")
    worker = AlfworldWorker(config, 1000, base, game_index=0)
    try:
        first, info = worker.reset(0)
        filename = info["extra.gamefile"][0]
        obs, _, _, _ = worker.step("look")
        second, info2 = worker.reset(0)
        assert info2["extra.gamefile"][0] == filename and first == second
        assert obs[0]
        return {"dataset": "alfworld", "valid_seen_games": 140, "fixed_reset": True, "step": "look", "passed": True}
    finally:
        worker.env.close()


def webshop_check():
    from agent_system.environments.env_package.webshop.envs import WebshopWorker

    if not os.environ.get("JAVA_HOME"):
        data_root = Path(os.environ.get(
            "DATA_ROOT",
            "/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta",
        ))
        local_jdk = data_root / "runtime/java11"
        if (local_jdk / "bin/javac").is_file():
            os.environ["JAVA_HOME"] = str(local_jdk)
            os.environ.setdefault("JAVA_LD_LIBRARY_PATH", str(local_jdk / "lib/server"))
            os.environ["PATH"] = str(local_jdk / "bin") + os.pathsep + os.environ.get("PATH", "")

    path = ROOT / "agent_system/environments/env_package/webshop/webshop/data"
    worker = WebshopWorker([1000], {"observation_mode": "text", "num_products": None, "human_goals": False,
                                   "file_path": str(path / "items_shuffle_1000.json"),
                                   "attr_path": str(path / "items_ins_v2_1000.json")})
    try:
        first = worker.reset([0])[0]
        second = worker.reset([0])[0]
        assert first[0] == second[0] and first[1]["goal_index"] == 0
        result = worker.step(["search[shirt]"])[0]
        assert result[0] and "task_score" in result[3]
        goals = worker.get_goals()
        assert len(goals) >= 500
        return {"dataset": "webshop", "available_goals": len(goals), "fixed_test_goals": 500,
                "fixed_reset": True, "step": "search[shirt]", "passed": True}
    finally:
        worker.close()


def scienceworld_check(data, tokenizer_path=None, ray_check=False):
    from agent_system.environments.env_package.scienceworld.catalog import (
        CATALOG_NAME, close_environment, configure_runtime, load_catalog,
    )
    from agent_system.environments.env_package.scienceworld.envs import ScienceWorldWorker
    from agent_system.environments.env_package.scienceworld.projection import scienceworld_projection
    from agent_system.environments.prompts.scienceworld import SCIENCEWORLD_TEMPLATE

    catalog = load_catalog(data / CATALOG_NAME)
    case = next(case for case in catalog["train"] if case["task"] == "find-non-living-thing")
    oracle = configure_runtime()()
    try:
        oracle.load(case["task"], case["variation"], catalog["simplifications"], generateGoldPath=True)
        actions = oracle.get_gold_action_sequence()
        assert actions
    finally:
        close_environment(oracle)

    worker = ScienceWorldWorker(200, catalog["simplifications"])
    tokenizer = None
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    longest_prompt = 0
    try:
        first = worker.reset([case])[0]
        second = worker.reset([case])[0]
        assert first[1]["task_description"] == second[1]["task_description"]
        assert first[1]["variation"] == second[1]["variation"] == case["variation"]
        parsed, formats = scienceworld_projection(["<think>Inspect.</think><action>look around</action>"])
        assert parsed == ["look around"] and formats == [True]
        _, reward, done, info = worker.step(["reset task"])[0]
        assert reward == 0 and not done and not info["is_action_valid"]
        worker.reset([case])
        total_reward, partial_turn = 0.0, None
        for turn, action in enumerate(actions, 1):
            _, reward, done, info = worker.step([action])[0]
            total_reward += reward
            if 0 < info["task_score"] < 1 and partial_turn is None:
                partial_turn = turn
            if done:
                break
        assert done and info["won"] and total_reward == 10.0 and info["task_score"] == 1.0
        assert worker.step(["look around"])[0][1] == 0.0

        # One real reset from each task category, with prompt-size verification.
        seen = set()
        for candidate in catalog["train"]:
            if candidate["task"] in seen:
                continue
            seen.add(candidate["task"])
            obs, details = worker.reset([candidate])[0]
            assert obs and details["task_description"] and details["available_actions"]
            if tokenizer is not None:
                prompt = SCIENCEWORLD_TEMPLATE.format(
                    task_description=details["task_description"], observation=obs, history="",
                    action_templates=", ".join(details["available_actions"]),
                    objects=", ".join(details["visible_objects"]),
                )
                n = len(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       add_generation_prompt=True, tokenize=True))
                longest_prompt = max(longest_prompt, n)
        assert len(seen) == len(catalog["official_splits"]) == 30
        assert longest_prompt < 4096
    finally:
        worker.close()

    assert partial_turn is not None
    worker = ScienceWorldWorker(partial_turn, catalog["simplifications"])
    try:
        worker.reset([case])
        for action in actions[:partial_turn]:
            _, reward, done, info = worker.step([action])[0]
            assert reward == 0
        assert done and not info["won"] and info["termination_reason"] == "timeout"
        assert 0 < info["task_score"] < 1
    finally:
        worker.close()

    result = {"dataset": "scienceworld", "task_types": len(seen), "train_variations": len(catalog["train"]),
              "monitor_cases": len(catalog["monitor"]), "test_cases": len(catalog["test"]),
              "gold_path_reward": total_reward, "partial_progress_timeout_reward": 0,
              "fixed_reset": True, "invalid_reset_blocked": True, "passed": True}
    if tokenizer is not None:
        result["max_initial_prompt_tokens"] = longest_prompt
    if ray_check:
        result.update(scienceworld_ray_check(data, tokenizer))
    return result


def scienceworld_ray_check(data, tokenizer=None):
    import tempfile
    import ray
    from omegaconf import OmegaConf
    from agent_system.environments.env_manager import make_envs

    with tempfile.TemporaryDirectory(prefix="sw-ray-", dir="/tmp") as temp:
        ray.init(address="local", num_cpus=4, include_dashboard=False, _temp_dir=temp,
                 object_store_memory=128 * 1024 * 1024)
        train = val = None
        try:
            config = OmegaConf.create({"data": {"train_batch_size": 2, "val_batch_size": 2},
                                      "trainer": {"val_only": False},
                                      "env": {"env_name": "scienceworld/ScienceWorldEnv", "seed": 0,
                                              "max_steps": 3, "history_length": 2, "rollout": {"n": 2},
                                              "resources_per_worker": {"num_cpus": 0.25},
                                              "scienceworld": {"catalog_path": str(data / "scienceworld_tasks.json"),
                                                               "envs_per_worker": 2}}})
            train, val = make_envs(config)
            obs, infos = train.reset(None)
            assert len(obs["text"]) == 4
            for a, b in ((infos[0], infos[1]), (infos[2], infos[3])):
                assert (a["task_id"], a["variation"]) == (b["task_id"], b["variation"])
            _, rewards, dones, _ = train.step(["<think>Inspect.</think><action>look around</action>"] * 4)
            assert len(rewards) == 4 and not dones.any()
            _, infos = val.reset([{"task_index": 5}, {"task_index": 9}])
            _, repeat = val.reset([{"task_index": 5}])
            assert repeat[0]["task_id"] == infos[0]["task_id"] and repeat[0]["variation"] == infos[0]["variation"]
            _, rewards, _, _ = val.step(["<think>Inspect.</think><action>look around</action>"])
            assert len(rewards) == 1
            result = {"ray_group_and_eval_reset": True}
            if tokenizer is not None:
                scripted_scienceworld_rollout(config, val, tokenizer, Path(temp))
                result["scripted_rollout_and_diagnostics"] = True
            return result
        finally:
            for manager in (train, val):
                if manager is not None:
                    manager.envs.close()
            ray.shutdown()


def scripted_scienceworld_rollout(config, manager, tokenizer, temp_dir):
    """Exercise the real collector with scripted token responses on CPU."""
    import numpy as np
    import torch
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from verl.trainer.ppo.scienceworld_metrics import collect_episodes, summarize_episodes, write_episodes

    config.data.max_prompt_length = 4096
    config.data.truncation = "error"
    config.data.return_raw_chat = True
    config.algorithm = {"filter_groups": {"enable": False}}
    response_ids = tokenizer.encode("<think>Inspect.</think><action>look around</action>", add_special_tokens=False)

    class ScriptedActor:
        world_size = 2

        def generate_sequences(self, batch):
            prompts = batch.batch["input_ids"]
            responses = torch.tensor([response_ids] * len(batch), dtype=torch.long)
            mask = torch.cat((batch.batch["attention_mask"], torch.ones_like(responses)), dim=-1)
            return DataProto.from_dict(tensors={"prompts": prompts, "responses": responses,
                                                "input_ids": torch.cat((prompts, responses), dim=-1),
                                                "attention_mask": mask,
                                                "position_ids": compute_position_id_with_mask(mask)})

    initial = DataProto.from_dict(
        tensors={"input_ids": torch.zeros((1, 1), dtype=torch.long)},
        non_tensors={"raw_prompt": np.array([[{"role": "user", "content": ""}]], dtype=object),
                     "data_source": np.array(["scienceworld"], dtype=object),
                     "env_kwargs": np.array([{"task_index": 5}], dtype=object)},
    )
    batch = TrajectoryCollector(config, tokenizer).multi_turn_loop(initial, ScriptedActor(), manager, is_train=False)
    episodes = collect_episodes(batch)
    assert len(episodes) == 1 and episodes[0]["turns"] == config.env.max_steps
    assert episodes[0]["termination"] == "timeout" and not episodes[0]["success"]
    assert sum(episodes[0]["rewards"]) == 0.0 and all(episodes[0]["valid_actions"])
    assert episodes[0]["response_tokens"] == [len(response_ids)] * config.env.max_steps
    metrics = summarize_episodes(episodes, "val/scienceworld")
    assert metrics["val/scienceworld/timeout_rate"] == 1.0
    destination = temp_dir / "scienceworld.jsonl"
    write_episodes(destination, episodes, 0, "validation")
    assert json.loads(destination.read_text())["reference_length"] >= 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["alfworld", "webshop", "scienceworld"])
    parser.add_argument("--data", type=Path, help="ScienceWorld manifest directory")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer for ScienceWorld prompt-size checks")
    parser.add_argument("--ray-check", action="store_true", help="Also test a small isolated ScienceWorld CPU Ray cluster")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES='' for this CPU-only check")
    if args.dataset == "scienceworld":
        from agent_system.environments.env_package.scienceworld.catalog import DATA_ROOT
        data = args.data or Path(os.environ.get("DATA_ROOT", str(DATA_ROOT))) / "manifests/scienceworld"
        result = scienceworld_check(data, args.tokenizer, args.ray_check)
    else:
        result = alfworld_check() if args.dataset == "alfworld" else webshop_check()
    print(json.dumps(result, indent=2))
