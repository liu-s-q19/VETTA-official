# 本地训练入口

`base.sh` 统一模型、数据、通信、节点数和保存位置；`vetta.sh`、`ppo.sh`、`ppo_star.sh`、`turn_ppo.sh`、`gigpo.sh` 选择方法并覆盖各自参数。原 `examples/` 和论文发布配方继续保留。

默认模型为本地 `MODEL_HOME/Qwen/Qwen3-1___7B`，`MODEL_HOME` 默认指向 `/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models`。不下载模型或安装依赖。PPO/PPO*/Turn-PPO 的完整 critic 层数从模型 `config.json` 读取；VETTA 默认保留 2 层双头 critic。Qwen3 默认关闭 thinking。

各方法脚本默认直接启动训练，不需要额外参数或 `MODE=train`：

```bash
./scripts/train/vetta.sh
./scripts/train/ppo.sh
./scripts/train/ppo_star.sh
./scripts/train/turn_ppo.sh
./scripts/train/gigpo.sh
```

选择其中一个方法运行，默认 ALFWorld；不要在同一组 GPU 上同时启动这些命令。当前本地只有两卡，供调试；正式单节点 8 卡或双节点共 16 卡训练由用户运行，节点/GPU 数从调度环境读取。Agent 的执行边界和训练/评测命令见根目录 `AGENTS.md`。

本地调试优先只查看配置（不创建实验目录，不启动 Ray 或训练）：

```bash
MODE=config bash scripts/train/vetta.sh
MODE=config DATASET=webshop bash scripts/train/turn_ppo.sh
MODE=config bash scripts/train/gigpo.sh --set algorithm.gamma=0.9
```

准备实际实验时，可选择任意一个方法脚本：

```bash
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/vetta.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/ppo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/ppo_star.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/turn_ppo.sh
DATASET=alfworld RUN_ID=trial-01 bash scripts/train/gigpo.sh
```

方法名包含在默认实验名中，这些方法的目录各自独立。默认 150 次更新、每 5 步验证/保存。这里只提供命令，本次修改没有启动训练。

输出分开保存，`PROJECT_NAME` 默认 `vetta_local`，`EXP_NAME` 默认为数据集/方法/模型名，`RUN_ID` 默认当前时间：

| 内容 | 默认路径 |
| --- | --- |
| Checkpoint | `ckpts/$PROJECT_NAME/$EXP_NAME/$RUN_ID/` |
| TensorBoard | `tensorboard_log/$PROJECT_NAME/$EXP_NAME/$RUN_ID/` |
| Console、配置和验证记录 | `vetta-work/runs/$PROJECT_NAME/$EXP_NAME/$RUN_ID/` |

可分别设置 `CKPTS_ROOT`/`CKPTS_DIR`、`TB_ROOT`/`TENSORBOARD_DIR` 和 `OUTPUT_DIR`。TensorBoard 使用 `console,tensorboard` logger，其路径会传入 Ray runtime environment，包含远端 TaskRunner。查看曲线：

```bash
tensorboard --logdir ./tensorboard_log
```

常用覆盖项：`STUDENT_MODEL`、`DATASET`、`DATA_ROOT`、`DATA`、`ALFWORLD_DATA`、`CUDA_VISIBLE_DEVICES`、`GPUS_PER_NODE`、`ACTOR_MICRO`、`CRITIC_MICRO`、`ROLLOUT_TP`、`TOTAL_TRAINING_STEPS`、`SAVE_FREQ`、`TEST_FREQ`。命令末尾的 `--set KEY=VALUE` 优先级最高，例如：

```bash
MODE=config STUDENT_MODEL=/path/to/another/qwen3 bash scripts/train/ppo.sh \
  --set actor_rollout_ref.actor.optim.lr=2e-6
```

微批默认每卡 1；有效 mini-batch 和 rollout 数保持方法配方。`MODE=smoke` 选择短流程；`MODE=eval RESUME=/path/to/checkpoints/latest DECODE_SEED=123` 选择完整评测。评测用的 `CKPTS_DIR` 必须指向已训练 checkpoint 的父目录；恢复训练也需要显式复用原 `CKPTS_DIR`，并为日志/TensorBoard 选择新的 `RUN_ID`。

节点变量参考 G-OPD 的 baseline：

- `MASTER_ADDR` 默认取 `DISTRIBUTED_MASTER_HOSTS` 的第一项。
- `MASTER_PORT` 默认取 `LUBAN_AVAILBLE_PORT_0`，否则为 6386。
- `NODE_RANK` 默认取 `DISTRIBUTED_NODE_RANK`，`NNODES` 默认取 `DISTRIBUTED_NODE_COUNT`，本地缺省为单节点。
- 每节点 GPU 数从 `CUDA_VISIBLE_DEVICES` 获取，也可显式指定匹配的 `GPUS_PER_NODE`。当前启动器支持每节点 2/4/8 卡，rollout TP 默认 2。
- 多节点在各节点启动同一方法脚本，设置相同的 `RUN_ID`、模型/数据路径和节点参数。rank 0 启动 Ray head，其他节点加入；head 等待每个节点都有足量空闲 GPU 后启动训练。也可设置 `RAY_ADDRESS` 连接已有集群。
- 保留可覆盖的 NCCL timeout、heartbeat、blocking-wait 设置。当前容器默认 `NCCL_P2P_DISABLE=1`、`NCCL_CUMEM_ENABLE=0`、`VLLM_ATTENTION_BACKEND=FLASH_ATTN`。需要指定网卡时直接设置 `NCCL_SOCKET_IFNAME` 等环境变量。
- Ray 组件端口和 worker port range 可按参考 baseline 的 `RAY_*_PORT` 变量覆盖；退出时只清理本脚本创建的 Ray node，不执行全局 `ray stop`。连接已有集群时不清理外部节点。

新增方法时复制一个短方法脚本，设置 `METHOD`，在 `METHOD_OVERRIDES=("key=value" ...)` 中声明差异，然后 source `base.sh` 并调用 `run_training "$@"`。修改已有方法时仅改它自己的覆盖项。

WebShop 1000 商品环境的 CPU reset/search 检查已通过（6910 个可用 goal）。JDK 11 位于 `DATA_ROOT/runtime/java11`，spaCy `en_core_web_sm` 3.8.0、`faiss-cpu` 1.10.0 与 Lucene 索引已准备好；启动器会自动设置 JDK 路径。现有 `verl` 包版本未改。此检查不代表已完成 WebShop 训练或 Fixed500 端点评测。此前 4B 模型保存时触及 72GiB 容器 RAM 上限。
