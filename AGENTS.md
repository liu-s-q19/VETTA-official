# 项目工作约定

## 执行边界

- 本目录是 VETTA 项目，当前本地机器只有 **2 张 NVIDIA H20（每卡 96GB）**，用于代码、配置和短流程调试。
- **正式单节点 8 卡、双节点共 16 卡训练由用户自行提交和运行。** 未收到用户明确要求时，agent 不在本地启动完整训练、完整评测或长时间 GPU 作业；优先使用配置预览、单元测试和 CPU 环境检查。
- 训练 `.sh` 的默认行为必须是直接启动训练；不要为了本地只有两卡，就把默认改成 `config`、`smoke` 或要求额外的启动开关。本地调试时显式选择调试模式。
- 保留现有 `verl` Python 环境中的核心包版本。不要因参考依赖版本不同就自动升级/降级 Torch、Transformers、vLLM、Ray；安装缺包或调整环境时遵循当前会话中的用户授权。
- 不下载新的 LLM 模型；默认复用下面的本地权重。没有用户要求时不改变算法、数据分割、评测任务索引或训练预算。

## 模型、数据与输出路径

默认模型在 `scripts/train/base.sh` 统一定义，可由环境变量覆盖：

```bash
MODEL_HOME=${MODEL_HOME:-"/nfs/dataset-ofs-prediction/rl_lab/liushiqi/llm/huggingface/models"}
STUDENT_MODEL=${STUDENT_MODEL:-"${MODEL_HOME}/Qwen/Qwen3-1___7B"}
```

当前默认模型为 Qwen3-1.7B（目录名称含三个下划线：`Qwen3-1___7B`），28 层、hidden size 2048。Qwen3 默认关闭 thinking。PPO/PPO*/Turn-PPO 的完整 critic 深度从实际模型 `config.json` 读取；VETTA 默认是 2 层共享双头 critic。

数据根目录：

```text
/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta/
├── alfworld/                 # 完整环境资产；ALFWORLD_DATA 指向这里
├── alfworld-smoke/           # 仅调试用的 8 个训练任务视图，正式训练不要使用
├── webshop/data/             # 商品、属性、人工指令 JSON
├── runtime/java11/           # WebShop 专用 JDK 11，不修改 verl Python 环境
└── manifests/
    ├── alfworld/             # train.parquet、monitor.parquet、test.parquet
    └── webshop/              # train.parquet、monitor.parquet、test.parquet
```

- ALFWorld 有效任务：train 3553、Seen 140、Unseen 134、valid_train 200；当前正式评测入口使用 **Seen140**。
- WebShop 使用 **1000 商品版本**，当前正式评测入口使用 **Fixed500 任务索引**；1000 商品与 500 评测任务是不同数量。
- Parquet 保存模拟器槽位/任务索引，实际目标和观察由环境生成；不要将这些清单当作独立的问答或 SFT 语料。
- WebShop 的三份 JSON 已软链接到仓库 `agent_system/environments/env_package/webshop/webshop/data/`，实际数据保留在上述数据根目录。JDK 11 位于 `runtime/java11`，spaCy `en_core_web_sm` 为 3.8.0，Pyserini 使用的缺包 `faiss-cpu` 为 1.10.0；Lucene indexes 已按 1000 商品生成。启动器会自动设置 JDK 路径，`verl` 中已有包版本未改。WebShop CPU reset/search 检查已通过。
- 不把大数据和模型搬进 Git 仓库。

输出按数据集和方法/模型尺寸命名，`PROJECT_NAME` 默认取 `DATASET`，`EXP_NAME` 默认是 `${METHOD}_${MODEL_SIZE}`（例如 `ppo_1.7b`），`RUN_ID` 默认当前时间：

| 内容 | 路径 |
| --- | --- |
| Checkpoint | `ckpts/$PROJECT_NAME/$EXP_NAME/` |
| TensorBoard event | `tensorboard_log/$PROJECT_NAME/$EXP_NAME/` |
| Console、resolved config、验证记录 | `vetta-work/runs/$PROJECT_NAME/$EXP_NAME/$RUN_ID/` |

`vetta-work/`、`tensorboard_log/`、`ckpts/` 已加入 Git 忽略规则。可复用的启动代码应放在 `scripts/train/`，不要只放在被忽略的工作目录中。TensorBoard 与 checkpoint 必须使用独立目录树。
Checkpoint 使用稳定路径以便断点续训；控制台记录按 `RUN_ID` 分开。同一 TensorBoard 目录下多次运行的 event 会作为同一个 TensorBoard run 展示。新建独立 checkpoint 实验时显式设置独立 `CKPTS_DIR`。

## 关键训练命令

从仓库根目录直接执行任意一个脚本即可训练，**不需要额外参数或 `MODE=train`**：

```bash
./scripts/train/vetta.sh
./scripts/train/ppo.sh
./scripts/train/token_ppo.sh
./scripts/train/turn_ppo.sh
./scripts/train/gigpo.sh
```

上面的命令是备选入口，不要把五个方法同时启动在同一组 GPU 上。默认使用 ALFWorld、本地 Qwen3-1.7B、150 次更新；训练开始前不做验证，之后每 10 步验证/保存。切换 WebShop 只需要选择数据集：

```bash
DATASET=webshop ./scripts/train/vetta.sh
```

`base.sh` 维护公共路径、logger、通信和资源设置；方法脚本用 `METHOD` 与 `METHOD_OVERRIDES` 声明差异。新增或修改方法时在这个公共基础上覆盖，不复制整份公共脚本。命令末尾的 `--set KEY=VALUE` 可用于可选覆盖，不是启动训练的必需参数。

### 用户的正式 8 卡 / 2 节点 16 卡作业

- 单节点 8 卡：在用户分配的 8 卡节点运行同一条 `./scripts/train/<method>.sh`；脚本自动读取可见 GPU，不要把卡数写死为本地两卡。
- 双节点共 16 卡：在两台各有 8 卡的节点运行相同的方法脚本。调度平台提供 `DISTRIBUTED_NODE_COUNT=2`、`DISTRIBUTED_NODE_RANK=0/1`、`DISTRIBUTED_MASTER_HOSTS` 和 `LUBAN_AVAILBLE_PORT_0`。脚本自动解析节点/主节点地址；rank 0 启动训练，rank 1 加入 Ray 集群。
- 如果调度平台没有提供这些变量，手工部署需要设置可互通的 `MASTER_ADDR`、相同 `MASTER_PORT`、`NNODES=2`、各自 `NODE_RANK=0/1`。这是集群连接信息，不能从本地两卡机器猜测。
- 两个节点应使用相同代码、模型/数据路径和实验设置；建议统一 `RUN_ID`。每节点 8 卡时，`CUDA_VISIBLE_DEVICES` 应包含该节点的 8 张卡。
- 当前公共参数默认 `NCCL_P2P_DISABLE=1`、`NCCL_CUMEM_ENABLE=0`、`VLLM_ATTENTION_BACKEND=FLASH_ATTN`，均允许用户覆盖。保留 baseline 中的 timeout、heartbeat、blocking-wait 参数；指定通信网卡时设置 `NCCL_SOCKET_IFNAME` 等环境变量。
- 不运行全局 `ray stop` 或结束其他实验的进程；启动代码只清理本次创建的 Ray node。`RAY_ADDRESS` 可连接用户准备好的已有集群。

## 关键评测命令

完整评测由用户在正式资源上执行，必须指向真实、完整的训练 checkpoint。默认配方最终训练到 step150，使用 decoding seeds **123、456、789**，ALFWorld Seen140 / WebShop Fixed500。

以下示例评测 ALFWorld VETTA；`TRAIN_RUN_ID` 用于标记评测日志，可填训练控制台目录对应的 run ID。checkpoint 目录固定为数据集/方法/模型尺寸，不含 `RUN_ID`。其他方法替换 `EXP_NAME` 和方法脚本；WebShop 同时设置 `DATASET=webshop`。

```bash
TRAIN_RUN_ID=实际训练RUN_ID
export PROJECT_NAME=alfworld
export EXP_NAME=vetta_1.7b
export CKPTS_DIR="$PWD/ckpts/$PROJECT_NAME/$EXP_NAME"

test "$(cat "$CKPTS_DIR/latest_checkpointed_iteration.txt")" = 150
for seed in 123 456 789; do
  MODE=eval RESUME="$CKPTS_DIR/latest" DECODE_SEED="$seed" \
    RUN_ID="eval-$TRAIN_RUN_ID-seed$seed" ./scripts/train/vetta.sh || break
done

EVAL_ROOT="$PWD/vetta-work/runs/$PROJECT_NAME/$EXP_NAME"
python scripts/summarize_eval.py \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed123" \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed456" \
  "$EVAL_ROOT/eval-$TRAIN_RUN_ID-seed789"
```

`summarize_eval.py` 只汇总同一个 step150 checkpoint、相同模型/任务清单和三个指定 seeds 的完整评测；自定义训练步数不应误标为这个端点评测协议。评测控制台记录采用新的 `RUN_ID`，TensorBoard 使用数据集/方法/模型尺寸目录，checkpoint 路径复用稳定的训练目录。

## 本地两卡调试与检查

优先使用不启动 Ray/训练的配置预览：

```bash
MODE=config ./scripts/train/vetta.sh
MODE=config ./scripts/train/gigpo.sh
MODE=config DATASET=webshop ./scripts/train/turn_ppo.sh
python -m pytest -q tests/release
```

CPU 环境检查：

```bash
ALFWORLD_DATA=/nfs/dataset-ofs-nmgvoyagermodel-prediction/rl_lab/liushiqi/llm/dataset/vetta/alfworld \
  CUDA_VISIBLE_DEVICES='' python scripts/check_envs.py alfworld
CUDA_VISIBLE_DEVICES='' python scripts/check_envs.py webshop
```

WebShop 检查会自动发现 `DATA_ROOT/runtime/java11` 下的本地 JDK；训练启动器也会自动设置并传给 Ray worker。

只有用户要求 GPU 短流程时，才运行 `MODE=smoke ./scripts/train/<method>.sh`。它是两次更新、短 horizon 的调试流程，不代表完整训练或基准成功率。

查看日志与曲线：

```bash
tail -f vetta-work/runs/<项目>/<实验>/<运行>/console.log
tensorboard --logdir ./tensorboard_log
```

## 已知环境状态

- 现有 `verl` 环境核心依赖已安装，已有包版本保持不变。使用本地模型和数据，不重新安装 editable verl 到其他源码目录；启动器通过 `PYTHONPATH` 优先加载当前仓库。
- ALFWorld reset/look、Qwen3 critic CPU 前后向检查通过；之前 4B VETTA 流程走到首轮更新后的 checkpoint 保存。
- 此前 4B checkpoint 保存触发了容器 **72GiB RAM 上限**下的 OOM；宿主机 `free -h` 不代表容器内存配额。不能把这个失败归因于缺包，也不能声称默认 1.7B 或 8/16 卡完整保存已经实测通过。
- WebShop 1000 商品环境的 CPU reset/search 检查已通过，当前可用 goal 数 6910；另用 Pyserini 对 Lucene `indexes` 做了 `shirt` 查询并返回结果。当前只验证了单环境 reset 和一次 `search[shirt]`，没有运行完整训练或 500 任务端点评测。`python -m pip check` 仍报告 OpenCV/NumPy、Outlines、antlr 等既有环境冲突；这次 WebShop 检查未依赖这些冲突项。
- 之前通过了配置/回归测试和 TensorBoard event 写入/读回检查；不等于多节点通信和完整训练/评测验收。报告时区分已验证项与待验证项。

更多入口说明见 `scripts/train/README.md`；本地历史诊断保存在被忽略的 `vetta-work/`。

## ScienceWorld 新增实验配方

- Qwen2.5-1.5B 实验入口为 `scripts/train/scienceworld/<method>.sh`，默认直接训练 250 步，10 步验证/保存，128 条真实轨迹/update，100 个最大交互 turn。环境保持完整，无官方简化选项。初始 VETTA residual scale 为 1.0，尚待正式实验验证。
- 数据与运行时在原 `DATA_ROOT` 下的 `manifests/scienceworld/`、`runtime/scienceworld-1.2.3/`。复用 `runtime/java11/`；独立运行时包含 `scienceworld==1.2.3`、`py4j==0.10.9.9`，已有 `verl` 核心包未改。`SCIENCEWORLD_PYTHON_PATH` 可覆盖运行时位置。
- 官方 30 类任务的 train/dev/test variation 分别为 3592/1796/1819；训练使用全部官方 train fold，固定 Monitor128 来自 dev，Fixed500 来自 test。保留 `scienceworld_tasks.json`、`reference_lengths.json` 和索引清单，禁止在同一实验的续训或评测中改变任务编号。
- 严格满分成功 reward=10，其他终止 reward=0。原生进度分数及超时另行记录。ScienceWorld 的默认端点评测为 step250、Fixed500、decoding seeds 123/456/789，与原有 ALFWorld/WebShop step150 正式协议分别管理。
- 新增 `scienceworld_trajectories.jsonl` 和 TensorBoard 逐轨迹长度/参考长度分组诊断。配置与全部 30 类 CPU reset、oracle 成功、部分进度超时、隔离 Ray 分组交互和 scripted-token rollout 已检查；正式训练及完整评测仍需用户资源。详见 `scripts/train/scienceworld/README.md`。
