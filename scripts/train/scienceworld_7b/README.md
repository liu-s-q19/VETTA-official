# ScienceWorld 训练与评测

ScienceWorld 7B 方法入口默认以公开的 Early Experience IL 权重热启动：`/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/huggingface/models/ScienceWorld/early-experience-qwen2.5-7b/il`。正式配方使用官方 1.2.3 模拟器、完整环境（不使用简化选项）、严格终点二值奖励。以下配置为初始实验配方，尚需在正式资源上测量初始策略的成功率和训练成本后确认训练预算。

## 环境和数据

数据根默认与 ALFWorld、WebShop 一致，复用现有 Java 11。ScienceWorld 及唯一新增依赖已安装在共享的独立 Python 运行时，核心 `verl` Python 包未修改。

| 内容 | 路径 |
| --- | --- |
| Python 运行时 | `$DATA_ROOT/runtime/scienceworld-1.2.3/` |
| Java 11 | `$DATA_ROOT/runtime/java11/` |
| 训练/验证/测试清单 | `$DATA_ROOT/manifests/scienceworld/` |
| 任务及 variation 目录 | `scienceworld_tasks.json` |
| 参考动作路径长度 | `reference_lengths.json` |
| 目录与清单 SHA256 | `manifest.json` |

在新的机器需要重建运行时和数据时，可以运行下列命令，现有共享目录已准备完成。

```bash
DATA_ROOT=/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta
python -m pip install --no-deps --target "$DATA_ROOT/runtime/scienceworld-1.2.3" \
  scienceworld==1.2.3 py4j==0.10.9.9
CUDA_VISIBLE_DEVICES='' DATA_ROOT="$DATA_ROOT" python scripts/prepare_data.py scienceworld \
  --output "$DATA_ROOT/manifests/scienceworld"
CUDA_VISIBLE_DEVICES='' DATA_ROOT="$DATA_ROOT" python scripts/prepare_scienceworld_references.py \
  --data "$DATA_ROOT/manifests/scienceworld" --split train monitor test --workers 8
```

官方 API 共返回 30 个任务类别，3,592 个训练 variation、1,796 个开发 variation、1,819 个测试 variation。训练从完整 train fold 采样，train parquet 为 128 个 simulator slot。Monitor128 从官方 dev fold 固定、按类别尽量均衡抽样，Fixed500 从官方 test fold 固定抽样，二者都覆盖 30 个类别。GRPO/GiGPO 的 8 条组内轨迹使用相同 task/variation，各自拥有独立模拟器。

已生成 658 条参考路径长度（30 个训练校准样本及全部 128 个监控、500 个测试任务），数据目录外的 Git 仓库不保存模拟器 JAR 和数据。参考长度来自相同版本、相同简化设置下的 ScienceWorld canonical oracle，未逐条回放证明它们成功，也未假定其为最短路径。

| 固定任务集 | P50 | P90 | P95 | Short ≤20 | Medium 21–50 | Long >50 | 参考长度 >200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monitor128 | 28 | 103 | 143 | 49 | 39 | 40 | 1 |
| Fixed500 | 29 | 144 | 148 | 210 | 89 | 201 | 6 |

本 7B 配方统一设置最多 100 个 agent turns；固定任务清单保持不变，超过上限的轨迹报告超时。ScienceWorld 的 canonical oracle 有较长的非最短参考路径，训练前应检查初始策略成功率；如需调整 horizon，应对所有方法统一调整并记录新的实验设置。

## 训练与评测入口

ScienceWorld 训练和评测共用 AgentGym 风格的 `Thought:` / `Action:` 提示与动作提取器；旧的 `<think>...</think><action>...</action>` 输出仍兼容。评测会在每条 episode 结束时向 console.log 输出累计完成数、成功数和实时 success rate。

以下均为备选训练入口，默认直接启动训练。相同 GPU 资源一次运行一个。

统一入口默认启动 Turn-PPO；用 `METHOD` 选择对照方法。它只路由到下方的正式方法脚本，公共配置仍由 `scripts/train/base.sh` 和 `configs/release/scienceworld.yaml` 提供。

```bash
./scripts/train/scienceworld_7b/launch.sh
METHOD=ppo ./scripts/train/scienceworld_7b/launch.sh
METHOD=grpo ./scripts/train/scienceworld_7b/launch.sh
```

```bash
./scripts/train/scienceworld_7b/ppo.sh
./scripts/train/scienceworld_7b/token_ppo.sh
./scripts/train/scienceworld_7b/token_ppo_shared.sh
./scripts/train/scienceworld_7b/token_ppo_shared_grad.sh
./scripts/train/scienceworld_7b/turn_ppo.sh
./scripts/train/scienceworld_7b/turn_ppo_shared.sh
./scripts/train/scienceworld_7b/turn_ppo_shared_grad.sh
./scripts/train/scienceworld_7b/grpo.sh
./scripts/train/scienceworld_7b/gigpo.sh
./scripts/train/scienceworld_7b/vetta.sh
```

公共参数：128 条真实训练轨迹/update，250 次更新，每 2 步保存 latest、每 10 步验证并按验证结果更新 best，最多交互 100 turns，prompt/response 长度 4096/512，history 长度 2，mini-batch 256。Monitor128 分批 32，Fixed500 分批 50。VETTA 的 `token_residual_scale=1.0` 沿用 ALFWorld 长 horizon 配方作为初始设置，尚未在 ScienceWorld 正式实验验证。用户可以通过现有环境变量和 `--set` 覆盖实验参数。

每个 Ray actor 默认最多持有 8 个独立 JVM，环境按需创建，默认每 JVM heap 上限 192 MiB（另有 JVM native memory）。CPU reference 生成使用更大的 heap。正式资源需要考虑长轨迹批量、并发 JVM 和 checkpoint 的宿主机内存成本。

本地配置预览：

```bash
MODE=config ./scripts/train/scienceworld_7b/turn_ppo.sh
MODE=config ./scripts/train/scienceworld_7b/turn_ppo_shared_grad.sh
```

正式训练 checkpoint 位于 `ckpts/scienceworld/<method>_il7b/`。训练完成后，可按默认 250 步端点评测执行：

```bash
TRAIN_RUN_ID=实际训练RUN_ID
CKPTS_DIR="$PWD/ckpts/scienceworld/turn_ppo_il7b"
test "$(cat "$CKPTS_DIR/latest_checkpointed_iteration.txt")" = 250
for seed in 123 456 789; do
  MODE=eval RESUME="$CKPTS_DIR/latest" DECODE_SEED="$seed" \
    RUN_ID="eval-$TRAIN_RUN_ID-seed$seed" ./scripts/train/scienceworld_7b/turn_ppo.sh || break
done
EVAL_ROOT="$PWD/vetta-work/runs/scienceworld/turn_ppo_il7b"
python scripts/summarize_eval.py \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed123" \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed456" \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed789"
```

严格满分成功记为 reward=10，其他终止 reward=0。超时且有部分进度依然记为失败；原生分数（除以 100）独立记录。各方法使用相同任务索引和奖励。终止后额外的填充 turn 不再产生奖励。评测输入保存 task catalog 和 reference length 文件哈希，汇总要求三个 seed 的哈希相同。

## 诊断日志与本地验证

TensorBoard 与 checkpoint 沿用独立目录树，控制台目录包含 `scienceworld_trajectories.jsonl`。每个真实 trajectory 记录任务类别 ID、variation、参考长度、成功/终止原因、每 turn prompt/response token 数、奖励及动作有效标记。TensorBoard 记录真实长度分位数、成功/失败条件均值、严格成功率、原生平均分、超时率和参考长度组成功率；训练还记录 GRPO 组相对奖励方差及具有非零优势的组比例。训练任务参考长度目前只覆盖 30 个校准样本，分组分析以完整覆盖 reference 的 monitor/test 为主。

CPU 环境验证及小型独立 Ray 分组检查：

```bash
CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false \
  python scripts/check_envs.py scienceworld \
  --tokenizer ckpts/scienceworld/turn_ppo_il7b/latest/actor --ray-check
python -m pytest -q tests/release
```

`--tokenizer` 指向本地有效的 Qwen2.5 tokenizer；也可使用 IL 初始模型 tokenizer，检查只读取 tokenizer 文件。CPU 检查包括全部 30 类任务 reset、严格成功的 oracle replay、部分进度超时 0 奖励、无效 reset 阻断、GRPO 组内一致 variation、固定监控索引重置和 scripted-token rollout 的日志检查。正式训练仍需能访问上述 IL 初始模型目录。

另外回放了三个包含科学实验操作的官方参考序列，分别用了 26、177、144 个实际 agent turns（熔点测量、未知表面摩擦、已知植物遗传），均获得严格满分和 +10 终点奖励。含最近两次交互的 prompt 在上述回放中最大约 2171 tokens。已有 ALFWorld 和 WebShop 的 CPU reset/step 回归检查也通过。

参考：[ScienceWorld](https://github.com/allenai/ScienceWorld)、[论文](https://aclanthology.org/2022.emnlp-main.775/)、[实验计划](../../../docs/EXPERIMENT_ANALYSIS_AND_PLAN.md)。
