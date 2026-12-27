#!/usr/bin/env bash
# Run on one 8-GPU node in the verl environment. MODE=config for CPU preview.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
export MODE=${MODE:-train}
[[ $MODE == config || $MODE == train ]] || exit 2
export NNODES=1 GPUS_PER_NODE=8
if [[ $MODE == config ]]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
fi
mkdir -p "$root/vetta-work"
out=$(mktemp -d "$root/vetta-work/conflict.XXXXXXXX")
echo "Results: $out"
# Instrument a private copy so concurrent jobs run the original code.
work=$out/probe
mkdir "$work"
cp -r scripts verl configs "$work/"
for item in agent_system gigpo assets recipe; do ln -s "$root/$item" "$work/$item"; done
python - "$work" <<'PY'
from pathlib import Path
import sys
base = Path(sys.argv[1]) / "verl"

def replace(file, old, new):
    path = base / file
    src = path.read_text()
    if src.count(old) != 1:
        raise RuntimeError(f"Check {file}: expected one occurrence of {old}")
    updated = src.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)

replace("trainer/ppo/ray_trainer.py", "                    if self.use_critic:\n                        with _timer(\"update_critic\", timing_raw):", """                    if not self.use_shared_critic or self.global_steps != self.total_training_steps:
                        raise RuntimeError("Expected one Turn-PPO diagnostic batch")
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):""")
trainer = "trainer/ppo/ray_trainer.py"
replace(trainer, "        self._load_checkpoint()", """        self._load_checkpoint()
        if self.global_steps != self.total_training_steps - 1:
            raise RuntimeError("Unexpected resume step for gradient probe")""")
replace(trainer, '                    metrics.update(self._update_turn_cost_controller())', '''                    from pathlib import Path
                    import json
                    result = Path(self.config.trainer.default_local_dir).parent / "conflict.json"
                    rows = sorted(result.parent.glob("batch-*.json"))
                    if not rows:
                        raise RuntimeError("Missing gradient measurements")
                    samples = [json.loads(p.read_text()) for p in rows]
                    summary = dict(step=self.global_steps-1, batches=len(samples),
                                   negative_fraction=sum(s["cosine"] < 0 for s in samples)/len(samples),
                                   mean_cosine=sum(s["cosine"] for s in samples)/len(samples))
                    result.write_text(json.dumps(summary, indent=2))
                    print("CONFLICT", result, summary, flush=True)
                    logger.finish()
                    return''')
replace("workers/fsdp_workers.py", "            metrics = self.shared_value_critic.update_critic(data=data)", """            self.shared_value_model.train_backbone = True
            self.actor_module_fsdp.zero_grad(set_to_none=True)
            metrics = self.shared_value_critic.update_critic(data=data)""")
for role, file in [('critic','workers/critic/dp_critic.py'), ('actor','workers/actor/dp_actor.py')]:
    replace(file, "                grad_norm = self._optimizer_step()", f"""                from verl.conflict_probe import capture
                capture(self, '{role}', mini_batch, batch_idx)
                grad_norm = torch.zeros((), device=mini_batch['input_ids'].device)""")
PY
cat > "$work/verl/conflict_probe.py" <<'PY'
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

pending = {}

def capture(worker, role, batch, index):
    module = worker.critic_module._actor_module if role == "critic" else worker.actor_module
    ids = batch["input_ids"].detach().cpu().numpy()
    signature = hashlib.sha256(ids.tobytes()).digest()
    # Qwen2 uses model.* for embeddings, decoder and final norm.
    params = [(name, p) for name, p in module.named_parameters() if "lm_head" not in name]
    if role == "critic":
        if index in pending:
            raise RuntimeError("Expected one critic epoch")
        pending[index] = (signature, {
            name: p.grad.detach().cpu().clone() for name, p in params if p.grad is not None
        })
        module.zero_grad(set_to_none=True)
        return
    expected, values = pending.pop(index)
    if expected != signature:
        raise RuntimeError("Actor and critic minibatches differ")
    stats = torch.zeros(3, device=batch["input_ids"].device, dtype=torch.float64)
    for name, p in params:
        if name not in values or p.grad is None:
            continue
        policy = p.grad.detach().float().flatten()
        value = values[name].to(policy.device, dtype=torch.float32).flatten()
        stats += torch.stack([policy @ policy, value @ value, policy @ value]).double()
    dist.all_reduce(stats)
    a, v, dot = stats.tolist()
    if not torch.isfinite(stats).all() or min(a, v) <= 0:
        raise RuntimeError(f"Invalid gradient norms {stats}")
    if dist.get_rank() == 0:
        row = dict(batch=index, actor_norm=a**0.5, value_norm=v**0.5,
                   cosine=dot/(a*v)**0.5, opposing_projection=max(0., -dot/a))
        path = Path(__file__).with_name(f"batch-{index}.json")
        path.write_text(json.dumps(row))
PY
cd "$work"
export REPO_ROOT=$work
export DATA_ROOT=${DATA_ROOT:-"$(dirname "$root")/../llm/dataset/vetta"}
for env in alfworld webshop; do
    recipe=qwen25_1_5b
    [[ $env != webshop ]] || recipe=workshop
    for method in turn_ppo_shared_grad turn_ppo_shared; do
        name=${method}_qwen25_1.5b
        source_dir=$root/ckpts/$env/$name
        slot=${SLOT:-latest}
        [[ $slot == latest || $slot == best ]] || exit 2
        tracker=${slot}_checkpointed_iteration.txt
        step=$(<"$source_dir/$tracker")
        [[ $step =~ ^[0-9]+$ ]]
        dest=$out/$env/$method
        mkdir -p "$dest/checkpoints/$slot"
        cp "$source_dir/$tracker" "$dest/checkpoints/"
        for part in actor data.pt; do
            test -e "$source_dir/$slot/$part"
            ln -s "$source_dir/$slot/$part" "$dest/checkpoints/$slot/$part"
        done
        test -s "$source_dir/$slot/actor/shared_value_head.pt"
        for rank in {0..7}; do
            test -s "$source_dir/$slot/actor/model_world_size_8_rank_$rank.pt"
        done
        if [[ $MODE == config ]]; then
            export STUDENT_MODEL=$source_dir/$slot/actor
        fi
        export DATASET=$env EXP_NAME=$name PROJECT_NAME=$env
        export CKPTS_DIR=$dest/checkpoints RESUME=$dest/checkpoints/$slot
        export OUTPUT_DIR=$dest/run TENSORBOARD_DIR=$dest/tb
        export TOTAL_TRAINING_STEPS=$((step+1)) TEST_FREQ=999999 SAVE_FREQ=999999
        echo "$env $method $slot step=$step"
        bash "scripts/train/$recipe/$method.sh" --set trainer.val_before_train=false
        if [[ $MODE == train ]]; then
            mv "$work"/verl/batch-*.json "$dest/"
            test -s "$dest/conflict.json"
        fi
    done
done
