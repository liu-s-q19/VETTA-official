"""Configuration checks for local launchers; never start Ray or training."""
import importlib.util
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

ROOT = Path(__file__).resolve().parents[2]


def preview(tmp_path, method, dataset="alfworld", extra_env=None, overrides=()):
    model = tmp_path / "models/Qwen/Qwen3-1___7B"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text('{"model_type":"qwen3","num_hidden_layers":28,"hidden_size":2048}')
    env = os.environ.copy()
    for name in ("STUDENT_MODEL", "TENSORBOARD_DIR", "RAY_ADDRESS", "MASTER_ADDR", "MASTER_PORT",
                 "TOTAL_TRAINING_STEPS", "RESUME", "DECODE_SEED", "SAVE_FREQ", "TEST_FREQ"):
        env.pop(name, None)
    env.update(MODE="config", DATASET=dataset, RUN_ID="preview", MODEL_HOME=str(tmp_path / "models"),
               REPO_ROOT=str(ROOT), CKPTS_ROOT=str(tmp_path / "ckpts"), TB_ROOT=str(tmp_path / "tb"),
               WORK_ROOT=str(tmp_path / "work"), PROJECT_NAME="test", EXP_NAME=method,
               CUDA_VISIBLE_DEVICES="0,1", GPUS_PER_NODE="2", NNODES="1", NODE_RANK="0",
               CONDA_DEFAULT_ENV="verl", CONDA_ENV="verl", ACTOR_MICRO="1", CRITIC_MICRO="1")
    env.update(extra_env or {})
    command = ["bash", str(ROOT / f"scripts/train/{method}.sh"), *overrides]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    return OmegaConf.create(result.stdout)


@pytest.mark.parametrize("dataset", ["alfworld", "webshop"])
@pytest.mark.parametrize("method,estimator,heads,layers", [
    ("vetta", "luna_unified", 2, 2), ("ppo", "gae", 1, 28),
    ("token_ppo", "sao_skip_observation", 1, 28), ("turn_ppo", "turn_ppo", 1, 28),
    ("gigpo", "gigpo", 1, 28),
])
def test_method_scripts_share_model_and_separate_outputs(tmp_path, dataset, method, estimator, heads, layers):
    config = preview(tmp_path, method, dataset)
    assert config.actor_rollout_ref.model.path == str(tmp_path / "models/Qwen/Qwen3-1___7B")
    assert config.algorithm.adv_estimator == estimator
    assert config.critic.model.num_value_heads == heads
    assert config.critic.model.override_config.num_hidden_layers == layers
    assert config.data.apply_chat_template_kwargs.enable_thinking is False
    assert list(config.trainer.logger) == ["console", "tensorboard"]
    assert Path(config.trainer.default_local_dir).is_relative_to(tmp_path / "ckpts")
    runtime = config.ray_init.runtime_env.env_vars
    assert Path(runtime.TENSORBOARD_DIR).is_relative_to(tmp_path / "tb")
    assert runtime.NCCL_P2P_DISABLE == "1"
    assert runtime.VLLM_ATTENTION_BACKEND == "FLASH_ATTN"
    assert not (tmp_path / "ckpts").exists()  # config preview is read-only
    assert not (tmp_path / "tb").exists()


def test_full_critic_uses_overridden_model_depth_and_cli_wins(tmp_path):
    model = tmp_path / "qwen3-4b"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3","num_hidden_layers":36}')
    config = preview(tmp_path, "token_ppo", extra_env={"STUDENT_MODEL": str(model), "GAMMA": "0.8"},
                     overrides=("--set", "algorithm.gamma=0.7", "--set", "ray_init.num_cpus=4"))
    assert config.critic.model.override_config.num_hidden_layers == 36
    assert config.algorithm.gamma == 0.7
    assert config.ray_init.num_cpus == 4


@pytest.mark.parametrize("launcher,train_backbone", [
    ("token_ppo_shared", False), ("token_ppo_shared_grad", True),
])
def test_qwen25_token_shared_launchers_preview(tmp_path, launcher, train_backbone):
    config = preview(tmp_path, f"qwen25_1_5b/{launcher}")
    assert config.algorithm.adv_estimator == "sao_skip_observation"
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "vanilla"
    assert config.actor_rollout_ref.shared_critic.train_backbone is train_backbone
    assert config.trainer.total_training_steps == 250
    assert config.data.apply_chat_template_kwargs.enable_thinking is False


@pytest.mark.parametrize("method", [
    "vetta", "ppo", "token_ppo", "token_ppo_shared", "token_ppo_shared_grad",
    "turn_ppo", "turn_ppo_shared", "turn_ppo_shared_grad", "turn_ppo_cost", "gigpo", "grpo",
])
def test_webshop_launchers_preview_training_schedule(tmp_path, method):
    config = preview(tmp_path, f"workshop/{method}")
    assert config.trainer.total_training_steps == 375
    assert config.trainer.total_epochs >= 375
    assert config.trainer.save_freq == config.trainer.test_freq == 15
    assert config.data.val_batch_size == 128
    assert config.env.max_steps == 15


def test_webshop_launcher_schedule_overrides(tmp_path):
    config = preview(tmp_path, "workshop/turn_ppo", extra_env={
        "TOTAL_TRAINING_STEPS": "400", "SAVE_FREQ": "20", "TEST_FREQ": "20",
    }, overrides=("--set", "trainer.total_training_steps=450"))
    assert config.trainer.total_training_steps == config.trainer.total_epochs == 450
    assert config.trainer.save_freq == config.trainer.test_freq == 20


@pytest.mark.parametrize("method", [
    "vetta", "ppo", "token_ppo", "token_ppo_shared", "token_ppo_shared_grad",
    "turn_ppo", "turn_ppo_shared", "turn_ppo_shared_grad", "gigpo", "grpo",
])
def test_scienceworld_launchers_preview(tmp_path, method):
    config = preview(tmp_path, f"scienceworld/{method}")
    assert config.env.env_name == "scienceworld/ScienceWorldEnv"
    assert config.env.max_steps == 100
    assert config.data.train_batch_size * config.env.rollout.n == 128
    assert config.trainer.total_training_steps == config.trainer.total_epochs == 250
    assert config.data.val_batch_size == 32
    assert config.trainer.monitor_validation_size == 128
    assert config.env.scienceworld.validation_split == "monitor"
    assert config.env.scienceworld.catalog_path.endswith("/scienceworld/scienceworld_tasks.json")
    assert config.trainer.scienceworld_diagnostics_path.endswith("scienceworld_trajectories.jsonl")


def test_multinode_preview_connects_without_local_startup_arguments(tmp_path):
    config = preview(tmp_path, "vetta", extra_env={"NNODES": "4", "NODE_RANK": "2",
                     "DISTRIBUTED_MASTER_HOSTS": "10.1.2.3,10.1.2.4", "LUBAN_AVAILBLE_PORT_0": "6387"})
    assert config.trainer.nnodes == 4
    assert config.trainer.n_gpus_per_node == 2
    assert config.ray_init.address == "10.1.2.3:6387"
    assert "num_cpus" not in config.ray_init and "_temp_dir" not in config.ray_init


def test_group_smoke_keeps_multiple_rollouts(tmp_path):
    spec = importlib.util.spec_from_file_location("run", ROOT / "scripts/run.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = runner.parser().parse_args(["alfworld", "smoke", "--method", "gigpo", "--model", "/tmp/model",
                                      "--data", "/tmp/data", "--output", "/tmp/run", "--checkpoints", "/tmp/ckpt"])
    assert runner.build_config(args).env.rollout.n >= 2


def test_multinode_gigpo_counts_generated_trajectories(tmp_path):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    config = preview(tmp_path, "gigpo", extra_env={"NNODES": "4", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "GPUS_PER_NODE": "8"})
    assert config.data.train_batch_size == 16 and config.env.rollout.n == 8
    trainer = SimpleNamespace(config=config, use_critic=False, use_turn_critic=False,
                              use_reference_policy=True, use_turn_cost=False, turn_cost_cfg={})
    RayPPOTrainer._validate_config(trainer)


def test_turn_ppo_actor_only_evaluation_resets_training_loss(tmp_path):
    spec = importlib.util.spec_from_file_location("run", ROOT / "scripts/run.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = runner.parser().parse_args(["alfworld", "eval", "--method", "turn_ppo", "--model", "/tmp/model",
                                      "--data", "/tmp/data", "--output", "/tmp/run", "--checkpoints", "/tmp/ckpt",
                                      "--resume", "/tmp/ckpt/latest", "--decode-seed", "123"])
    config = runner.build_config(args)
    assert config.trainer.val_only
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "vanilla"


def test_cluster_readiness_requires_free_gpus_on_each_node():
    spec = importlib.util.spec_from_file_location("ray_cluster", ROOT / "scripts/train/ray_cluster.py")
    cluster = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cluster)
    nodes = [{"NodeID": name, "Alive": True, "Resources": {"GPU": 8}} for name in ("a", "b")]
    assert not cluster.cluster_ready(nodes, {"a": {"GPU": 8}, "b": {"GPU": 0}}, 2, 4)
    assert cluster.cluster_ready(nodes, {"a": {"GPU": 4}, "b": {"GPU": 4}}, 2, 4)
