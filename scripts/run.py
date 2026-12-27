"""Resolve a release profile and launch training without implicit path defaults."""
import argparse
import json
import os
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def validate_args(args):
    if args.gpus not in (2, 4, 8):
        raise ValueError("Supported GPU counts are 2, 4, and 8 (rollout TP=2)")
    if args.nnodes <= 0:
        raise ValueError("--nnodes must be positive")
    mini = 64 if args.dataset == "webshop" else 256
    world_size = args.gpus * args.nnodes
    for micro in (args.actor_micro, args.critic_micro):
        if micro <= 0 or mini % world_size or (mini // world_size) % micro:
            raise ValueError("Micro-batch must divide the per-GPU mini-batch")
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.val_batch is not None and args.val_batch <= 0:
        raise ValueError("--val-batch must be positive")
    if args.tensorboard_dir is not None:
        tb, ckpt = args.tensorboard_dir.resolve(), args.checkpoints.resolve()
        if tb == ckpt or tb.is_relative_to(ckpt) or ckpt.is_relative_to(tb):
            raise ValueError("TensorBoard and checkpoints must use separate directory trees")
    if args.mode == "eval" and args.val_batch is not None:
        expected = {"alfworld": 140, "webshop": 100, "scienceworld": 50}[args.dataset]
        if args.val_batch != expected:
            raise ValueError(f"Endpoint evaluation fixes --val-batch to {expected}")
    if args.initial_model and args.mode != "eval":
        raise ValueError("--initial-model is only valid with mode=eval")
    if args.initial_model and args.resume is not None:
        raise ValueError("--initial-model cannot be combined with --resume")


def build_config(args):
    from omegaconf import OmegaConf

    validate_args(args)
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "verl/trainer/config/ppo_trainer.yaml"),
        OmegaConf.load(ROOT / "configs/release/common.yaml"),
        OmegaConf.load(ROOT / "configs/release" / f"{args.dataset}.yaml"),
    )
    config.actor_rollout_ref.model.path = str(args.model.resolve())
    config.critic.model.path = str(args.model.resolve())
    config.data.train_files = str(args.data.resolve() / "train.parquet")
    split = "test" if args.mode == "eval" else "monitor"
    config.data.val_files = str(args.data.resolve() / f"{split}.parquet")
    config.trainer.experiment_name = args.name
    config.trainer.validation_metrics_path = str(args.output.resolve() / "validation.jsonl")
    if args.dataset == "scienceworld":
        config.env.scienceworld.catalog_path = str(args.data.resolve() / "scienceworld_tasks.json")
        config.env.scienceworld.validation_split = split
        config.trainer.scienceworld_diagnostics_path = str(args.output.resolve() / "scienceworld_trajectories.jsonl")
    config.trainer.default_local_dir = str(args.checkpoints.resolve())
    config.trainer.n_gpus_per_node = args.gpus
    config.trainer.nnodes = args.nnodes
    config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = args.actor_micro
    config.critic.ppo_micro_batch_size_per_gpu = args.critic_micro
    config.critic.forward_micro_batch_size_per_gpu = args.critic_micro
    if args.method == "grpo":
        config.algorithm.adv_estimator = "grpo"
        config.data.train_batch_size = 16
        config.env.rollout.n = 8
    elif args.method != "vetta":
        config.critic.model.num_value_heads = 1
        model_config_path = args.model / "config.json"
        model_config = json.loads(model_config_path.read_text()) if model_config_path.is_file() else {}
        config.critic.model.override_config.num_hidden_layers = model_config.get("num_hidden_layers", 28)
        if args.method == "ppo":
            config.algorithm.adv_estimator = "gae"
        elif args.method in {"token_ppo", "token_ppo_shared", "token_ppo_shared_grad"}:
            config.algorithm.adv_estimator = "sao_skip_observation"
        elif args.method in {"turn_ppo", "turn_ppo_shared", "turn_ppo_shared_grad", "turn_ppo_cost"}:
            config.algorithm.adv_estimator = "turn_ppo"
            config.algorithm.gamma = config.algorithm.lam = 0.95
            config.actor_rollout_ref.actor.policy_loss.loss_mode = "turn_ppo"
            if args.method == "turn_ppo_cost":
                config.algorithm.turn_cost.enabled = True
        elif args.method == "gigpo":
            config.algorithm.adv_estimator = "gigpo"
            config.algorithm.gamma = 0.95
            config.data.train_batch_size = 16
            config.env.rollout.n = 8
        if args.method in {"token_ppo_shared", "token_ppo_shared_grad", "turn_ppo_shared", "turn_ppo_shared_grad"}:
            config.algorithm.shared_actor_critic = True
            config.critic.train_backbone = args.method.endswith("_shared_grad")
            # The shared value head reads the actor's current backbone.
            config.actor_rollout_ref.model.use_remove_padding = False
            config.critic.model.use_remove_padding = False
            config.critic.model.enable_gradient_checkpointing = False
    if args.mode == "smoke":
        world_size = args.gpus * args.nnodes
        # Keep multiple samples per task for critic-free group advantages.
        config.env.rollout.n = 2 if args.method in {"gigpo", "grpo"} else 1
        config.data.train_batch_size = world_size
        config.data.val_batch_size = world_size
        config.actor_rollout_ref.actor.ppo_mini_batch_size = world_size
        config.critic.ppo_mini_batch_size = world_size
        config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 1
        config.critic.ppo_micro_batch_size_per_gpu = 1
        config.critic.forward_micro_batch_size_per_gpu = 1
        config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = 1
        config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = 1
        config.trainer.total_epochs = 2
        config.trainer.total_training_steps = 2
        config.trainer.val_before_train = False
        config.trainer.test_freq = -1
        config.trainer.save_freq = 1
        config.trainer.checkpoint_slot_mode = "latest_only"
        # Same GAE/alpha/gamma; horizon is deliberately shorter only for a smoke.
        config.env.max_steps = 3
    if args.resume is not None:
        resume = args.resume.resolve()
        if resume.name in {"latest", "best"}:
            if args.checkpoints.resolve() != resume.parent:
                raise ValueError("For latest/best, --checkpoints must be its parent directory")
            if resume.name == "latest":
                config.trainer.resume_mode = "auto"
            else:
                config.trainer.resume_mode = "resume_path"
                config.trainer.resume_from_path = str(resume)
        elif re.fullmatch(r"global_step_\d+", resume.name):
            config.trainer.resume_mode = "resume_path"
            config.trainer.resume_from_path = str(resume)
        else:
            raise ValueError("--resume must name latest, best, or global_step_<N>")
    if args.mode == "eval":
        if (args.resume is None and not args.initial_model) or args.decode_seed is None:
            raise ValueError("eval requires --resume (or --initial-model) and --decode-seed")
        # A fixed trained Actor needs no Critic for inference. Avoid loading or
        # allocating a new Critic whose RNG could contaminate the comparison.
        config.algorithm.adv_estimator = "gigpo"
        config.actor_rollout_ref.actor.policy_loss.loss_mode = "vanilla"
        config.env.rollout.n = 1
        config.trainer.val_only = True
        config.trainer.val_before_train = True
        if args.initial_model:
            config.trainer.resume_mode = "disable"
        config.trainer.test_freq = config.trainer.save_freq = -1
        config.data.val_batch_size = {"alfworld": 140, "webshop": 100, "scienceworld": 50}[args.dataset]
        config.actor_rollout_ref.rollout.seed = args.decode_seed
        config.trainer.monitor_validation_size = 140 if args.dataset == "alfworld" else 500
    if args.steps is not None:
        config.trainer.total_training_steps = args.steps
    if args.val_batch is not None:
        config.data.val_batch_size = args.val_batch
    config.ray_init._temp_dir = str(args.ray_dir.resolve())
    if args.ray_address:
        # Resource/startup arguments are invalid when connecting to an existing cluster.
        config.ray_init = OmegaConf.create({"address": args.ray_address})
    if args.local_profile:
        config.data.apply_chat_template_kwargs = {"enable_thinking": False}
    if args.tensorboard_dir is not None:
        config.trainer.logger = ["console", "tensorboard"]
    if args.project is not None:
        config.trainer.project_name = args.project
    overrides = OmegaConf.from_dotlist(args.overrides)
    config = OmegaConf.merge(config, overrides)
    # The training manifests can contain just one batch per epoch. Allow enough
    # epochs to reach the resolved update budget, including CLI overrides.
    # The trainer stops at total_training_steps even with multiple batches.
    if (args.mode in {"train", "config"} and config.trainer.total_training_steps is not None
            and "total_epochs" not in overrides.get("trainer", {})):
        config.trainer.total_epochs = max(config.trainer.total_epochs, config.trainer.total_training_steps)
    # Pass driver settings explicitly to Ray tasks, including on other nodes.
    if "runtime_env" not in config.ray_init:
        config.ray_init.runtime_env = {}
    if "env_vars" not in config.ray_init.runtime_env:
        config.ray_init.runtime_env.env_vars = {}
    env_vars = config.ray_init.runtime_env.env_vars
    if args.tensorboard_dir is not None:
        env_vars["TENSORBOARD_DIR"] = str(args.tensorboard_dir.resolve())
    env_vars["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    for name, value in os.environ.items():
        if name.startswith(("NCCL_", "TORCH_NCCL_", "VLLM_")) or name in (
            "ALFWORLD_DATA", "JAVA_HOME", "JAVA_LD_LIBRARY_PATH", "JAVA_TOOL_OPTIONS", "SCIENCEWORLD_PYTHON_PATH",
            "TORCH_DISTRIBUTED_DEBUG",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VETTA_TORCH_PORT_RANGE",
        ):
            env_vars[name] = value
    if config.algorithm.get("shared_actor_critic", False) and args.mode != "eval":
        config.actor_rollout_ref.shared_critic = OmegaConf.create(
            OmegaConf.to_container(config.critic, resolve=True)
        )
    validate_resolved_config(config)
    return config


def validate_resolved_config(config):
    """Check the effective settings after method and user overrides."""
    if not config.trainer.val_only:
        steps = config.trainer.total_training_steps
        if steps is not None and steps <= 0:
            raise ValueError("trainer.total_training_steps must be positive")
        if config.trainer.total_epochs <= 0:
            raise ValueError("trainer.total_epochs must be positive")
    if config.algorithm.get("shared_actor_critic", False) and not config.trainer.get("val_only", False):
        if config.algorithm.adv_estimator not in {"turn_ppo", "sao_skip_observation"}:
            raise ValueError("Shared actor/value backbone supports Turn-PPO and Token-PPO only")
        if config.actor_rollout_ref.actor.strategy != "fsdp":
            raise ValueError("Shared actor/value backbone currently supports FSDP1 only")
        if config.actor_rollout_ref.model.use_remove_padding or config.critic.model.use_remove_padding:
            raise ValueError("Shared actor/value backbone requires padded text forward passes")
        if int(config.critic.model.num_value_heads) != 1:
            raise ValueError("Shared actor/value backbone requires one value head")
        if config.critic.model.fsdp_config.param_offload or config.actor_rollout_ref.actor.fsdp_config.param_offload:
            raise ValueError("Shared actor/value backbone does not support parameter offload")
    world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
    if world_size <= 0:
        raise ValueError("Total GPU count must be positive")
    tp = config.actor_rollout_ref.rollout.tensor_model_parallel_size
    if tp <= 0 or world_size % tp:
        raise ValueError("Rollout tensor parallel size must divide the total GPU count")
    n = config.env.rollout.n
    if n <= 0 or min(config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu, config.critic.ppo_micro_batch_size_per_gpu) <= 0:
        raise ValueError("Rollout and micro-batch counts must be positive")
    sampling_n = config.actor_rollout_ref.rollout.n
    per_gpu_mini = config.actor_rollout_ref.actor.ppo_mini_batch_size * sampling_n
    if per_gpu_mini % world_size:
        raise ValueError("Actor mini-batch times rollouts must divide evenly across GPUs")
    per_gpu_mini //= world_size
    if per_gpu_mini % config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu:
        raise ValueError("Actor micro-batch must divide the effective per-GPU mini-batch")
    critic_mini = config.critic.ppo_mini_batch_size * sampling_n
    if critic_mini % world_size or (critic_mini // world_size) % config.critic.ppo_micro_batch_size_per_gpu:
        raise ValueError("Critic micro-batch must divide the effective per-GPU mini-batch")
    if config.algorithm.adv_estimator in {"gigpo", "grpo"} and not config.trainer.val_only and n < 2:
        raise ValueError(f"{config.algorithm.adv_estimator} training needs at least two rollouts per task")
    if not config.trainer.val_only and config.data.train_batch_size * n % world_size:
        raise ValueError("Training trajectories (tasks times environment rollouts) must divide evenly across GPUs")
    turn = config.algorithm.adv_estimator == "turn_ppo"
    if turn != (config.actor_rollout_ref.actor.policy_loss.loss_mode == "turn_ppo"):
        raise ValueError("Turn-PPO requires the matching advantage estimator and policy loss")
    if (config.trainer.get("checkpoint_slot_mode", "legacy") == "best_latest"
            and not config.trainer.get("val_only", False)):
        save_freq = int(config.trainer.save_freq)
        test_freq = int(config.trainer.test_freq)
        if save_freq <= 0 or test_freq <= 0 or max(save_freq, test_freq) % min(save_freq, test_freq) != 0:
            raise ValueError(
                "best_latest requires positive validation/save frequencies, with validation/save frequencies dividing one another"
            )


def validate_inputs(args, config):
    import pyarrow.parquet as pq

    for required in [args.model / "config.json", Path(config.data.train_files), Path(config.data.val_files)]:
        if not required.is_file():
            raise FileNotFoundError(required)
    model_config = json.loads((args.model / "config.json").read_text())
    if args.local_profile:
        if model_config.get("model_type") not in ("qwen2", "qwen3") or not model_config.get("num_hidden_layers"):
            raise ValueError("Local profiles support text Qwen2/Qwen3 models with a valid layer count")
    elif (model_config.get("model_type") != "qwen2" or model_config.get("num_hidden_layers") != 28
          or model_config.get("hidden_size") != 1536):
        raise ValueError("These release profiles target Qwen2.5-1.5B-Instruct (28 text layers)")
    if args.mode == "eval" or args.dataset == "scienceworld":
        key = {"alfworld": "game_index", "webshop": "goal_index", "scienceworld": "task_index"}[args.dataset]
        expected = 140 if args.dataset == "alfworld" else (500 if args.mode == "eval" else 128)
        records = pq.read_table(config.data.val_files).to_pylist()
        indices = [record.get("env_kwargs", {}).get(key) for record in records]
        if indices != list(range(expected)):
            raise ValueError(f"Evaluation manifest must be exactly ordered {key}=0..{expected - 1}")
    if args.dataset == "scienceworld":
        from agent_system.environments.env_package.scienceworld.catalog import load_catalog

        catalog_path = Path(config.env.scienceworld.catalog_path)
        catalog = load_catalog(catalog_path)
        split = "test" if args.mode == "eval" else "monitor"
        if config.env.scienceworld.validation_split != split:
            raise ValueError("ScienceWorld validation split must match the selected manifest")
        if len(catalog[split]) != expected or len(catalog["train"]) < config.data.train_batch_size:
            raise ValueError("ScienceWorld catalog size disagrees with the configured task manifest")
        manifest = json.loads((args.data / "manifest.json").read_text())
        if manifest["scienceworld_catalog"]["sha256"] != file_sha256(catalog_path):
            raise ValueError("ScienceWorld task catalog checksum differs from the manifest")
        for fold, path in (("train", Path(config.data.train_files)), (split, Path(config.data.val_files))):
            if manifest["files"][fold]["sha256"] != file_sha256(path):
                raise ValueError(f"ScienceWorld {fold} parquet checksum differs from the manifest")
    if args.resume is not None:
        if not (args.resume / "actor").is_dir():
            raise FileNotFoundError(args.resume / "actor")
        if (args.mode != "eval" and args.method not in {"gigpo", "grpo", "token_ppo_shared", "token_ppo_shared_grad", "turn_ppo_shared", "turn_ppo_shared_grad"}
                and not (args.resume / "critic").is_dir()):
            raise FileNotFoundError(args.resume / "critic")
        if args.mode == "train" and args.method == "turn_ppo_cost":
            for required in ("data.pt", "turn_cost_controller.json"):
                if not (args.resume / required).is_file():
                    raise FileNotFoundError(args.resume / required)
        if args.resume.name == "latest":
            tracker = args.resume.parent / "latest_checkpointed_iteration.txt"
            if not tracker.is_file() or not tracker.read_text().strip().isdigit():
                raise ValueError("latest requires a valid latest_checkpointed_iteration.txt; never silently restart")
        elif args.resume.name == "best":
            tracker = args.resume.parent / "best_checkpointed_iteration.txt"
            if not tracker.is_file() or not tracker.read_text().strip().isdigit():
                raise ValueError("best requires a valid best_checkpointed_iteration.txt")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover_turn_ppo_cost_latest(checkpoints):
    """Finish or roll back an interrupted latest-slot directory swap."""
    latest = checkpoints / "latest"
    previous = checkpoints / ".latest_previous"
    if not latest.exists() and previous.is_dir():
        previous.rename(latest)
    marker = latest / "checkpoint_step.txt"
    if marker.is_file():
        step = marker.read_text().strip()
        if not step.isdigit():
            raise ValueError(f"Invalid checkpoint step marker: {marker}")
        tracker = checkpoints / "latest_checkpointed_iteration.txt"
        if not tracker.is_file() or tracker.read_text().strip() != step:
            pending = checkpoints / "latest_checkpointed_iteration.txt.tmp"
            pending.write_text(step)
            pending.replace(tracker)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["alfworld", "webshop", "scienceworld"])
    p.add_argument("mode", choices=["config", "smoke", "train", "eval"])
    p.add_argument("--method", choices=["vetta", "ppo", "token_ppo", "token_ppo_shared", "token_ppo_shared_grad", "turn_ppo", "turn_ppo_shared", "turn_ppo_shared_grad", "turn_ppo_cost", "gigpo", "grpo"], default="vetta")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--name", default="vetta-release")
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--nnodes", type=int, default=1)
    p.add_argument("--local-profile", action="store_true", help="Allow local text Qwen2/Qwen3 models")
    p.add_argument("--tensorboard-dir", type=Path)
    p.add_argument("--project")
    p.add_argument("--ray-address")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--actor-micro", type=int, default=8)
    p.add_argument("--critic-micro", type=int, default=8)
    p.add_argument("--steps", type=int)
    p.add_argument("--val-batch", type=int)
    p.add_argument("--resume", type=Path)
    p.add_argument("--decode-seed", type=int)
    p.add_argument("--initial-model", action="store_true",
                   help="Evaluate the pretrained model in --model without loading a training checkpoint")
    p.add_argument("--ray-dir", type=Path, default=Path("/tmp/vetta") / uuid.uuid4().hex[:8])
    return p


def main():
    from omegaconf import OmegaConf

    args = parser().parse_args()
    if args.method == "turn_ppo_cost" and args.mode == "train":
        recover_turn_ppo_cost_latest(args.checkpoints)
    config = build_config(args)
    if args.mode == "config":
        print(OmegaConf.to_yaml(config, resolve=True))
        return
    validate_inputs(args, config)
    if len(str(args.ray_dir)) > 45:
        raise ValueError("Keep --ray-dir short to avoid Ray Unix socket limits")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new output directory: {args.output}")
    if args.mode != "eval" and args.resume is None and args.checkpoints.exists() and any(args.checkpoints.iterdir()):
        raise FileExistsError(f"Refusing to overwrite checkpoint directory: {args.checkpoints}")
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError("GPU processes exist; do not overlap this job with other workloads")
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    if not args.ray_address:
        args.ray_dir.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_dir:
        tb = args.tensorboard_dir.resolve()
        ckpt = args.checkpoints.resolve()
        if tb == ckpt or tb.is_relative_to(ckpt) or ckpt.is_relative_to(tb):
            raise ValueError("TensorBoard and checkpoints must use separate directory trees")
        args.tensorboard_dir.mkdir(parents=True, exist_ok=True)
    path = args.output.resolve() / "resolved.yaml"
    OmegaConf.save(config, path, resolve=True)
    (args.output / "launch.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    inputs = {}
    for name, filename in {"model_config": args.model / "config.json", "train_data": Path(config.data.train_files),
                           "validation_data": Path(config.data.val_files)}.items():
        inputs[name] = {"path": str(filename.resolve()), "sha256": file_sha256(filename)}
    if args.dataset == "scienceworld":
        catalog_path = Path(config.env.scienceworld.catalog_path)
        inputs["scienceworld_catalog"] = {"path": str(catalog_path), "sha256": file_sha256(catalog_path)}
        references = catalog_path.with_name("reference_lengths.json")
        if references.is_file():
            inputs["scienceworld_reference_lengths"] = {"path": str(references), "sha256": file_sha256(references)}
    if args.resume is not None:
        actor_files = sorted(path for path in (args.resume / "actor").rglob("*") if path.is_file()
                             and (path.name.startswith("model_world_size_") or path.name.endswith(".safetensors")))
        if not actor_files:
            raise ValueError("No Actor weight files found in the checkpoint")
        inputs["actor_weights"] = {str(path.relative_to(args.resume)): file_sha256(path) for path in actor_files}
    (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN" if args.local_profile else "XFORMERS")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["VERL_ALLOW_MODEL_ONLY_CHECKPOINT"] = "1" if args.mode == "eval" and not args.initial_model else "0"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, "1")
    if args.dataset == "webshop":
        env.setdefault("JAVA_TOOL_OPTIONS", "-Xms32m -Xmx512m -XX:ActiveProcessorCount=1 -XX:+UseSerialGC")
    command = [sys.executable, "-m", "verl.trainer.main_ppo",
               "--config-path", str(path.parent), "--config-name", path.stem]
    print("Launching", command, flush=True)
    with (args.output / "console.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    (args.output / "exit.json").write_text(json.dumps({"returncode": result.returncode}) + "\n")
    print("Exit", result.returncode, "log", args.output / "console.log", flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
