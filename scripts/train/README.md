# 本地训练入口

`base.sh` 统一模型、数据、通信、节点数和保存位置；根目录的 `vetta.sh`、`ppo.sh`、`token_ppo.sh`、`turn_ppo.sh`、`gigpo.sh`、`grpo.sh` 是通用方法入口。Qwen2.5-1.5B-Instruct 专用入口集中在 `qwen25_1_5b/`，评测入口集中在 `eval/`。原 `examples/` 和论文发布配方继续保留。

WebShop 的 Qwen2.5 入口位于 [`workshop/`](workshop/README.md)，包含与 `qwen25_1_5b/` 对应的方法脚本，默认训练 375 步。

ScienceWorld 的 Qwen2.5 入口位于 [`scienceworld/`](scienceworld/README.md)，默认 250 步、100 个最大交互 turn；监控和端点评测分别使用独立官方 dev/test fold 中的固定 128/500 个任务。

默认模型为本地 `MODEL_HOME/Qwen/Qwen3-1___7B`，`MODEL_HOME` 默认指向 `/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models`。不下载模型或安装依赖。PPO/PPO*/Turn-PPO 的完整 critic 层数从模型 `config.json` 读取；VETTA 默认保留 2 层双头 critic。Qwen3 默认关闭 thinking。

各方法脚本默认直接启动训练，不需要额外参数或 `MODE=train`：

```bash
./scripts/train/vetta.sh
./scripts/train/ppo.sh
./scripts/train/token_ppo.sh
./scripts/train/turn_ppo.sh
./scripts/train/gigpo.sh
./scripts/train/grpo.sh
```

共享 backbone 入口为 `./scripts/train/qwen25_1_5b/turn_ppo_shared.sh`，默认实验名 `turn_ppo_shared_qwen25_1.5b`。value head 和优化器状态随 actor checkpoint 保存为 `actor/shared_value_head.pt`。

共享且让 value loss 回传到 actor backbone 的入口为 `./scripts/train/qwen25_1_5b/turn_ppo_shared_grad.sh`，默认实验名 `turn_ppo_shared_grad_qwen25_1.5b`。每次 critic mini-batch 会同时更新 value head 和 actor backbone，随后正常执行策略更新；actor 优化器状态保存在 actor checkpoint，value head 及其优化器状态保存在同一 checkpoint 下的 `actor/shared_value_head.pt`。

Token-PPO 的共享 backbone 入口为 `./scripts/train/qwen25_1_5b/token_ppo_shared.sh` 和 `./scripts/train/qwen25_1_5b/token_ppo_shared_grad.sh`，默认实验名分别为 `token_ppo_shared_qwen25_1.5b` 和 `token_ppo_shared_grad_qwen25_1.5b`。两者保留跨 turn 的逐 token GAE、逐 token PPO 损失和 `gamma=lam=1.0`；前者的 value loss 只更新 head，后者同时更新 actor backbone。checkpoint 中的共享 value head 位于 `actor/shared_value_head.pt`，重复运行会从完整的 `latest` 继续。

选择其中一个方法运行，默认 ALFWorld；不要在同一组 GPU 上同时启动这些命令。当前本地只有两卡，供调试；正式单节点 8 卡或双节点共 16 卡训练由用户运行，节点/GPU 数从调度环境读取。Agent 的执行边界和训练/评测命令见根目录 `AGENTS.md`。

Qwen2.5-1.5B-Instruct 实验可运行 `./scripts/train/qwen25_1_5b/` 下的 `ppo.sh`、`token_ppo.sh`、`token_ppo_shared.sh`、`token_ppo_shared_grad.sh`、`turn_ppo.sh`、`turn_ppo_shared.sh`、`turn_ppo_shared_grad.sh`、`turn_ppo_cost.sh`、`gigpo.sh`、`grpo.sh` 或 `vetta.sh`。这些入口默认训练到 250 次更新，支持用 `TOTAL_TRAINING_STEPS` 覆盖。`token_ppo.sh` 对应论文中的 PPO*：跨 turn 对生成 token 计算 GAE，以逐 token PPO ratio 更新。旧 `ppo_star_qwen25_1.5b` 结果已迁入 `token_ppo_qwen25_1.5b`，原始运行名保存在运行记录中。Turn-PPO 的两个共享 backbone 版本使用 turn GAE 和 response 级策略损失。四个共享版本均要求 FSDP1、文本模型、无 LoRA、无参数卸载。`turn_ppo_cost.sh` 在 Turn-PPO 上加可调平均 turn 预算，默认 15；超出预算时自动提高每 turn 惩罚，低于预算时降低。

评测入口位于 `eval/`：`./scripts/train/eval/initial_qwen25_1_5b.sh` 评测初始模型，`./scripts/train/eval/vetta_best_qwen25_1_5b.sh` 评测 VETTA 验证最佳 checkpoint。

本地调试优先只查看配置（不创建实验目录，不启动 Ray 或训练）：

```bash
MODE=config bash scripts/train/vetta.sh
MODE=config DATASET=webshop bash scripts/train/turn_ppo.sh
MODE=config bash scripts/train/qwen25_1_5b/turn_ppo_shared.sh
MODE=config bash scripts/train/gigpo.sh --set algorithm.gamma=0.9
```

准备实际实验时，可选择任意一个方法脚本：

```bash
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/vetta.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/ppo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/token_ppo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/turn_ppo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/gigpo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/grpo.sh
```

方法名包含在默认实验名中，这些方法的目录各自独立。默认 150 次更新；训练开始前不做验证，之后每 10 步验证/保存。这里只提供命令，本次修改没有启动训练。

输出按数据集和方法/模型尺寸命名：`PROJECT_NAME` 默认取 `DATASET`（`alfworld` 或 `webshop`），`EXP_NAME` 默认是 `${METHOD}_${MODEL_SIZE}`，模型尺寸从模型目录名读取（例如 `Qwen3-1___7B` 对应 `1.7b`）。`RUN_ID` 默认当前时间：

| 内容 | 默认路径 |
| --- | --- |
| Checkpoint | `ckpts/$PROJECT_NAME/$EXP_NAME/` |
| TensorBoard | `tensorboard_log/$PROJECT_NAME/$EXP_NAME/` |
| Console、配置和验证记录 | `vetta-work/runs/$PROJECT_NAME/$EXP_NAME/$RUN_ID/` |

Checkpoint 使用稳定的 dataset/method/model 目录，不含日期，便于断点续训；控制台记录按 `RUN_ID` 分开。TensorBoard 也使用稳定目录，同一目录下多次运行的 event 会作为同一个 TensorBoard run 展示。若要另开一组 checkpoint，可设置独立的 `CKPTS_DIR`。可通过 `PROJECT_NAME`、`MODEL_SIZE`、`EXP_NAME` 覆盖命名，也可分别设置 `CKPTS_ROOT`/`CKPTS_DIR`、`TB_ROOT`/`TENSORBOARD_DIR` 和 `OUTPUT_DIR`。TensorBoard 使用 `console,tensorboard` logger，其路径会传入 Ray runtime environment，包含远端 TaskRunner。查看曲线：

每个方法入口脚本开头都有可编辑的通用运行参数块（数据集、命名、步数、保存/验证频率和输出目录）；启动时传入的同名环境变量会覆盖脚本内默认值。方法算法参数仍在各自脚本的 `METHOD_OVERRIDES` 中配置。

```bash
tensorboard --logdir ./tensorboard_log
```

常用覆盖项：`STUDENT_MODEL`、`DATASET`、`DATA_ROOT`、`DATA`、`ALFWORLD_DATA`、`CUDA_VISIBLE_DEVICES`、`GPUS_PER_NODE`、`ACTOR_MICRO`、`CRITIC_MICRO`、`ROLLOUT_TP`、`TOTAL_TRAINING_STEPS`、`SAVE_FREQ`、`TEST_FREQ`。命令末尾的 `--set KEY=VALUE` 优先级最高，例如：

```bash
MODE=config STUDENT_MODEL=/path/to/another/qwen3 bash scripts/train/ppo.sh \
  --set actor_rollout_ref.actor.optim.lr=2e-6
```

微批默认每卡 1；有效 mini-batch 和 rollout 数保持方法配方。release 训练默认同时保存 `latest` 和按 `val/success_rate` 选择的 `best`；保存频率必须与验证频率对齐，避免某次保存没有对应的验证结果。评测可以用 `MODE=eval RESUME=/path/to/checkpoints/best DECODE_SEED=123` 读取最佳 checkpoint，也可以读取 `latest`。评测用的 `CKPTS_DIR` 必须指向已训练 checkpoint 的父目录；恢复训练需要复用原 `CKPTS_DIR`，并为控制台记录选择新的 `RUN_ID`。`qwen25_1_5b/` 下的方法重复运行时会自动从完整 `latest` checkpoint 续训；显式设置 `RESUME` 可指定其他 checkpoint。`turn_ppo_cost.sh` 写 `latest` 时先保存到临时目录，再切换目录；若切换过程被中断，下次启动会恢复上一个完整版本。保存期间需要容纳新旧两份 `latest` 的额外磁盘空间。通用方法入口仍需显式设置 `RESUME`。

节点变量参考 G-OPD 的 baseline：

- `MASTER_ADDR` 默认取 `DISTRIBUTED_MASTER_HOSTS` 的第一项。
- `MASTER_PORT` 默认取 `LUBAN_AVAILBLE_PORT_0`，否则为 6386。
- `NODE_RANK` 默认取 `DISTRIBUTED_NODE_RANK`，`NNODES` 默认取 `DISTRIBUTED_NODE_COUNT`，两者均可手动覆盖；没有调度变量时节点数缺省为 1。
- 每节点 GPU 数从 `CUDA_VISIBLE_DEVICES` 获取，也可显式指定匹配的 `GPUS_PER_NODE`。当前启动器支持每节点 2/4/8 卡，rollout TP 默认 2。
- 多节点在各节点启动同一方法脚本，设置相同的 `RUN_ID`、模型/数据路径和节点参数。rank 0 启动 Ray head，其他节点加入；head 等待每个节点都有足量空闲 GPU 后启动训练。也可设置 `RAY_ADDRESS` 连接已有集群。
- 保留可覆盖的 NCCL timeout、heartbeat、blocking-wait 设置。当前容器默认 `NCCL_P2P_DISABLE=1`、`NCCL_CUMEM_ENABLE=0`、`VLLM_ATTENTION_BACKEND=FLASH_ATTN`。需要指定网卡时直接设置 `NCCL_SOCKET_IFNAME` 等环境变量。
- 启动器通过 `ray_cluster.py` 创建本次作业的 Ray node；组件端口和 worker port range 可按 `RAY_*_PORT` 变量覆盖。退出时只清理本次创建的 node；连接已有集群时不清理外部节点。

新增方法时复制一个短方法脚本，设置 `METHOD`，在 `METHOD_OVERRIDES=("key=value" ...)` 中声明差异，然后 source `base.sh` 并调用 `run_training "$@"`。修改已有方法时仅改它自己的覆盖项。

GRPO 是无 critic 的完整轨迹组相对奖励基线：先按 `traj_uid` 汇总每条轨迹的各回合奖励，再在同一 `uid` 的 8 条轨迹之间计算相对优势，并将它赋给该轨迹全部回合的有效生成 token。release 配方使用 16 个任务、每任务 8 条 rollout（128 条轨迹/update），与 GiGPO 的采样预算一致；`scripts/run.py` 会为 GRPO 和 GiGPO 分别选择对应优势估计器。2026-11-28 的旧版 GRPO 运行使用回合即时奖励计算优势，已归档为 `grpo_turn_reward_legacy_qwen25_1.5b`；修正后的运行继续使用 `grpo_qwen25_1.5b`，不得从旧版 checkpoint 续训。

WebShop 1000 商品环境的 CPU reset/search 检查已通过（6910 个可用 goal）。JDK 11 位于 `DATA_ROOT/runtime/java11`，spaCy `en_core_web_sm` 3.8.0、`faiss-cpu` 1.10.0 与 Lucene 索引已准备好；启动器会自动设置 JDK 路径。现有 `verl` 包版本未改。此检查不代表已完成 WebShop 训练或 Fixed500 端点评测。此前 4B 模型保存时触及 72GiB 容器 RAM 上限。
