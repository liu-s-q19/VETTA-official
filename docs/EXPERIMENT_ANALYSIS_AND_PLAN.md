# VETTA 实验分析与下一步计划

更新时间：2026-12-20（当前 TensorBoard 训练记录）。

## 1. 实验结论

1. **长交互链任务更受益于 turn-level 信用分配。** ALFWorld 上 Turn-PPO 的学习速度和成功率显著领先 Token-PPO、GRPO；WebShop 上三者的差距缩小，Token-PPO 在部分训练阶段领先独立 critic 的 Turn-PPO。在相近训练成功率下，ALFWorld 的交互回合数仍约为 WebShop 的 4.2～4.9 倍。这支持 horizon 越长、turn-level 信用分配相对收益越大的假设。
2. **Turn-PPO 可以使用轻量化共享 critic。** 仅训练共享 actor backbone 上的 value head，ALFWorld 最终达到独立 critic 相同的成功率，WebShop 略高于独立 critic；ALFWorld 前中期仍由独立 critic 领先。
3. **Value 梯度回传到 actor backbone 可能干扰策略优化。** 两个环境中 Shared Grad 相比 Shared 均表现较弱，并出现较高的策略熵、KL、异常长回复等现象。其 critic explained variance 反而更高，说明 value target 拟合精度与策略性能的关系需要结合策略更新机制分析。
4. **Token-PPO 对 critic 实现更敏感。** ALFWorld 上共享 value head 的 Token-PPO 学习慢于独立 critic，Shared Grad 在已有训练阶段出现退化。WebShop 的对应共享 Token-PPO 实验尚缺，跨环境结论有待补齐。

这些结果为 VETTA 的 turn-level 与 token-level 联合建模提供实验动机。目前的证据来自单次训练曲线，任务 horizon、GAE 参数、策略目标和 critic 结构的独立因果作用仍需控制变量实验验证。

## 2. 数据来源与实验设置

- TensorBoard：`tensorboard_log/{alfworld,webshop}/*_qwen25_1.5b/`，实际配置和验证记录位于 `vetta-work/runs/` 对应实验目录。
- 仅比较 Qwen2.5-1.5B-Instruct 配方。训练 rollouts 为 128 条轨迹/update；PPO 类方法使用 128 个任务各 1 条，GRPO/GiGPO 使用 16 个任务各 8 条。
- 训练环境奖励均为成功 +10、失败 0；配置同时包含策略 KL loss 和无效动作惩罚。WebShop 原生商品匹配分数单独记录。
- ALFWorld 最大交互 50 turns，监控验证 Seen140，每 10 步评估。主要完整实验比较第 250 步；部分实验仍处于较早阶段。
- WebShop 1000 商品环境，最大交互 15 turns，监控验证 128 个任务，每 15 步评估，主要完整实验比较第 375 步。当前曲线中的 WebShop 验证使用 monitor128，正式端点评测仍使用 Fixed500。
- 续训 event 按时间顺序合并，同一 checkpoint 之后被重跑的步数以新训练记录替换。ALFWorld 两个共享 Turn-PPO 实验还各有一次第 251 步记录，主比较固定在第 250 步。普通 PPO 与两个共享 Token-PPO 实验尚无第 250 步结果。
- 主要成功率使用 `val/success_rate`。长度统计使用真实训练 rollout 的 `training/real_turn_rows`、`episode/length/mean`、`response_length/mean` 等标量；指标实现见 [metric_utils.py](../verl/trainer/ppo/metric_utils.py)。

## 3. 方法及 critic 实现

| 方法 | Critic | 优势估计与策略更新 |
| --- | --- | --- |
| PPO | 独立完整模型 | response 内 token GAE，token ratio |
| Token-PPO（PPO*） | 独立完整模型 | 跨 turn token GAE，token ratio |
| Token-PPO Shared | 共享 backbone，value loss 仅更新 head | 同 Token-PPO |
| Token-PPO Shared Grad | 共享 backbone，value loss 更新 head 与 backbone | 同 Token-PPO |
| Turn-PPO | 独立完整模型 | turn GAE，整段 response ratio |
| Turn-PPO Shared | 共享 backbone，value loss 仅更新 head | 同 Turn-PPO |
| Turn-PPO Shared Grad | 共享 backbone，value loss 更新 head 与 backbone | 同 Turn-PPO |
| GRPO | 无 critic | 8 条同任务轨迹的相对优势，token ratio |
| VETTA | 独立轻量双头 critic（默认 2 层） | turn/token 混合优势 |

现有 Token-PPO 使用 `gamma=lam=1.0`，Turn-PPO 使用 `gamma=lam=0.95`。独立 critic 使用实际模型完整深度，共享版本关闭 remove-padding。Shared Grad 通过 critic mini-batch 与 actor 优化器更新共享 backbone，然后继续策略更新。源码见 [core_algos.py](../verl/trainer/ppo/core_algos.py) 和 [shared_actor_value.py](../verl/workers/critic/shared_actor_value.py)。

## 4. 验证成功率结果

### ALFWorld Seen140

单位为 %，`—` 表示截至统计时点尚无对应验证记录。

| 方法 | Step 60 | Step 100 | Step 150 | Step 250 | 最后验证步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO | 12.1 | — | — | — | 60 |
| Token-PPO | 32.1 | 50.0 | 69.3 | 83.6 | 250 |
| Token-PPO Shared | 18.6 | 36.4 | — | — | 100 |
| Token-PPO Shared Grad | 0.7 | — | — | — | 60 |
| Turn-PPO | **70.0** | **87.9** | 90.0 | **94.3** | 250 |
| Turn-PPO Shared | 52.1 | 82.9 | **92.1** | **94.3** | 251 |
| Turn-PPO Shared Grad | 55.7 | 75.0 | 75.0 | 90.0 | 251 |
| GRPO | 15.0 | 28.6 | 38.6 | 71.4 | 250 |
| GiGPO | 56.4 | 80.7 | 87.9 | — | 150 |
| VETTA | 52.1 | 79.3 | 86.4 | — | 150 |
| Turn-PPO Cost | 39.3 | 75.7 | 90.0 | — | 150 |

首次达到 80% 验证成功率分别需要 Turn-PPO 80 步、Turn-PPO Shared 90 步、Turn-PPO Shared Grad 190 步和 Token-PPO 210 步。GRPO 在 250 步内未达到 80%。

当前 VETTA 曲线仅到 150 步，同阶段成功率为 86.4%，独立 Turn-PPO 为 90.0%，Shared Turn-PPO 为 92.1%。后续实验需要在统一预算下检验混合优势的收益。

### WebShop monitor128

| 方法 | Step 90 成功率 (%) | Step 150 成功率 (%) | Step 375 成功率 (%) | 最后 5 次成功率均值 (%) | Step 375 Task Score (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Token-PPO | **58.6** | 64.8 | 71.9 | 71.1 | 84.4 |
| Turn-PPO | 43.8 | 54.7 | 73.4 | 73.4 | 85.2 |
| Turn-PPO Shared | 56.2 | 64.1 | **75.0** | **74.8** | **87.0** |
| Turn-PPO Shared Grad | 19.5 | 46.9 | 60.2 | 58.4 | 62.6 |
| GRPO | 47.7 | 64.8 | 68.8 | 69.1 | 84.9 |

WebShop 尚无普通 PPO、共享 Token-PPO 两种实现、VETTA 和 GiGPO 的对应 Qwen2.5 曲线。最终前三种方法的成功率相差约 1～3 个百分点，需要通过多个训练 seed 和 Fixed500 评测确认稳定性。

## 5. Horizon 与生成长度分析

每条轨迹平均生成 token 数由各批次的真实 turn 行数乘以平均 response length 后求和，再除以轨迹总数。每 turn 的均值按真实 turn 数加权。Prompt token 与生成 token 分开统计。

第一个训练 batch（独立 Turn-PPO）：

| 指标 | ALFWorld | WebShop |
| --- | ---: | ---: |
| Turns / trajectory | 48.1 | 12.4 |
| Generated tokens / turn | 94.1 | 114.6 |
| Generated tokens / trajectory | 4,525 | 1,425 |
| Prompt tokens / turn | 485 | 1,160 |

第 151～250 步（按真实 trajectory 和 turn 加权）：

| 方法 | ALFWorld turns | ALFWorld tokens/turn | ALFWorld tokens/trajectory | WebShop turns | WebShop tokens/turn | WebShop tokens/trajectory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Turn-PPO | 11.3 | 38.8 | 440 | 5.2 | 65.2 | 338 |
| Turn-PPO Shared | 12.3 | 42.5 | 522 | 5.5 | 88.8 | 491 |
| Turn-PPO Shared Grad | 17.0 | 53.9 | 917 | 9.1 | 78.8 | 718 |
| Token-PPO | 24.4 | 75.4 | 1,836 | 5.6 | 104.7 | 582 |
| GRPO | 33.8 | 87.7 | 2,966 | 6.9 | 108.2 | 747 |

为降低不同收敛速度的影响，进一步筛选第 1～250 步训练成功率处于 65%～75% 的 batch：

| 方法 | ALFWorld turns | WebShop turns | ALFWorld tokens/turn | WebShop tokens/turn |
| --- | ---: | ---: | ---: | ---: |
| Turn-PPO | 25.7 | 5.2 | 51.6 | 65.0 |
| Turn-PPO Shared | 24.9 | 5.4 | 50.8 | 87.9 |
| Token-PPO | 27.1 | 5.6 | 76.2 | 104.4 |
| GRPO | 28.6 | 6.8 | 81.7 | 107.1 |

ALFWorld 的交互链明显更长。WebShop 的单次回复更长、观察信息更多，可能使单 turn 内部 token 级决策更加重要。训练前期 WebShop 的短轨迹也可能来自过早失败，需要用成功/失败条件统计进一步分析。

首次达到 70% 验证成功率的累计训练生成 token（百万）：

| 方法 | ALFWorld | WebShop |
| --- | ---: | ---: |
| Turn-PPO | **22.55** | **13.16** |
| Turn-PPO Shared | 26.57 | 15.92 |
| Token-PPO | 72.89 | 21.51 |
| GRPO | 119.67 | 24.40 |

这些成本仅包含有效训练轨迹的生成 token，未计入验证、prompt 和训练计算。Turn-PPO 在两个任务均显示生成 token 效率优势，ALFWorld 的优势更大。

逐 turn 训练日志没有保存，现有 TensorBoard 可以计算均值、极值、512 token 上限比例以及各批次均值的分位数；无法还原全量 turn 的精确分位数。控制台中抽样打印的验证回复数量少且有选择偏差，仅作辅助观察。后续应记录每条轨迹和每 turn 的长度及结果，便于计算真实分布。此前生成的本地分析图位于 `vetta-work/analysis/trajectory_length_comparison.png`。

## 6. Critic 梯度干扰与诊断

第 151～250 步平均 critic explained variance：

| Turn-PPO 实现 | ALFWorld | WebShop |
| --- | ---: | ---: |
| 独立 | 0.760 | 0.618 |
| Shared | 0.428 | 0.048 |
| Shared Grad | **0.829** | **0.801** |

WebShop 第 251～375 步策略指标：

| 指标 | Shared | Shared Grad |
| --- | ---: | ---: |
| 训练成功率 (%) | 74.4 | 56.5 |
| Actor entropy | 0.150 | 2.395 |
| PPO KL | 0.00051 | 0.00269 |
| PPO clip fraction (%) | 17.4 | 33.9 |
| Critic explained variance | 0.048 | 0.879 |

异常长度也提供了证据。ALFWorld Token-PPO Shared Grad 第 1～30 步达到 512 token 上限的回复占 4.39%，独立 Token-PPO 为 0.65%；WebShop Turn-PPO Shared Grad 第 31～60 步占 11.87%，独立 Turn-PPO 为 0.09%。

Shared Grad 会在策略更新前通过 value loss 修改 actor backbone。其修改缺少 PPO policy ratio 对 value 梯度的直接约束，这与观察到的策略分布变化一致。后续需要显式测量 value 与 policy 梯度的范数、方向相似度及 critic 更新前后的策略 KL，以检验梯度冲突假设。

此前考虑的长 response 触发整段 ratio clipping 假设，在对齐训练成功率后证据较弱。独立 Turn-PPO 在 45%～55% 成功率时两个环境的 clip fraction 为 30.0% 和 29.7%，在 65%～75% 时为 26.7% 和 25.2%。

## 7. 下一步实验：ScienceWorld

### 7.1 目标及任务选择

ScienceWorld 提供 30 种文本科学实验任务，例如测量熔点、测试导电性和混合化学物质，并提供参考专家轨迹。它同时包含多步状态转移和复杂推理，适合检验 turn-level 信用分配随 horizon 增长的相对收益，以及混合粒度优势的适用性。[ScienceWorld 论文](https://aclanthology.org/2022.emnlp-main.775/)，[官方环境](https://github.com/allenai/ScienceWorld)

优先复用现有 Qwen2.5-1.5B-Instruct。参考已有 [RLVMR 环境适配](https://github.com/Tencent/digitalhuman/blob/main/RLVMR/code/agent_system/environments/env_package/sciworld/envs.py) 和 [BEACON 实验](https://arxiv.org/html/2605.06078v1)，根据实际版本、任务变体和参考动作轨迹长度建立固定的训练、monitor 和 test 清单。已知参考轨迹代表一种可行方案，其长度未必是最优路径长度。使用预先固定的参考长度划分 Short/Medium/Long，并尽量在同种任务类型内部比较不同长度。

### 7.2 实现和评测协议

- [x] 确认官方环境版本、Java/Python 依赖、任务编号和 variation 接口。使用独立的 ScienceWorld 1.2.3 / py4j 0.10.9.9 运行时，复用 Java 11，现有 `verl` 核心包版本保持不变。
- [x] 实现 ScienceWorld 环境 wrapper、action projection、prompt、固定任务索引、release 配置和训练入口，见 [ScienceWorld 训练入口](../scripts/train/scienceworld/README.md)。
- [x] CPU 检查全部 30 类任务 reset、严格成功、部分进度超时、无效 reset、Ray 分组与固定索引、scripted rollout、真实长度诊断和环境关闭。生成 658 个参考路径长度。Monitor128 与 Fixed500 的 P95 分别为 143 和 148；当前所有 ScienceWorld 方法统一最多交互 100 turns，参考路径更长的固定任务仍保留并记录超时。默认实验配方保持完整环境（无简化选项）、250 次更新。
- [ ] 正式资源测量初始策略成功率和 JVM/训练批量资源需求，确认 horizon 和训练预算在所有方法中统一。
- [ ] 主实验使用与当前环境一致的稀疏终点奖励（严格满分成功 +10，否则 0），同时记录原生进度分数以及终止原因。若稀疏奖励导致所有方法缺乏有效成功信号，单独设计统一的终点部分分数或共同 cold-start 对照并保留对应实验标识。
- [x] 奖励适配中区分 `done`、timeout 和真正任务完成。RLVMR/BEACON 的部分公开实现使用 `done and score > 0`，会将超时但已有部分分数的轨迹纳入成功统计；本实现使用严格满分完成判定。必要时另行报告与相关工作兼容的宽松指标。[已确认的实现问题](https://github.com/ZJU-REAL/BEACON/issues/8)

### 7.3 实验矩阵与假设

| 优先级 | 方法或对照 | 研究问题 |
| --- | --- | --- |
| P0 | PPO、Token-PPO、GRPO、Turn-PPO | 不同参考长度组中 Turn-PPO 相对收益是否随 horizon 增长 |
| P0 | Turn-PPO Shared、Turn-PPO Shared Grad | 轻量共享 critic 的有效性与 value 梯度对策略的影响 |
| P0 | VETTA | 混合粒度在该环境的性能和采样效率 |
| P1 | 相同 GAE discount/trace 方案与相同 ratio 粒度的对照 | 分离优势估计粒度、折扣和 policy objective 的贡献 |
| P1 | Token-PPO Shared、Token-PPO Shared Grad | Token-level critic 对共享结构的敏感性是否可复现 |
| P1 | Value 梯度额外诊断及受控系数 | 检验梯度冲突假设 |

所有正式方法对齐模型、任务清单、奖励、prompt、rollout 数、训练更新预算和验证 seeds。GRPO 保留相同总轨迹预算下的组采样。先检查初始策略与不同任务组的成功信号，再共同确定正式配方。报告成功率随更新步、交互次数、生成 token 数的变化，并在相同评测任务上统计多个训练 seed 的均值与波动。

### 7.4 需要补充的日志

- [x] ScienceWorld 新增逐轨迹诊断 JSONL，记录 `traj_uid`、任务/variation、成功、终止原因、参考长度、turn 数，以及各 turn 的 reply token、prompt token、有效动作和即时奖励。
- [x] ScienceWorld TensorBoard 增加 P10/P50/P90/P95、均值和标准差、成功/失败条件长度均值、参考路径长度分组成功率、任务得分、超时率。现有 `response_length/clip_ratio` 继续记录训练 response 上限比例。
- [x] ScienceWorld 记录训练组内奖励方差和非零优势组比例，保留现有 critic explained variance、value loss、actor entropy、PPO KL 与 clipping。
- [ ] Shared Grad 增加 value 更新前后策略 KL 与梯度冲突诊断。
- [ ] 对照已有 ALFWorld/WebShop 数据，并补齐 WebShop 的共享 Token-PPO 与 VETTA，以及 ALFWorld 尚未完成的共享 Token-PPO 实验。

截至 2026-12-20，ScienceWorld 已接入并通过 CPU 环境、独立 Ray 小型交互和配置回归验证。额外的熔点测量、未知表面摩擦、植物遗传 reference replay 分别经过 26、177、144 个 agent turns，均获得满分。真实模型训练、初始策略评测和正式 Fixed500 结果仍待正式多卡资源验证。本地原始模型挂载暂不可访问，当前仅使用已有 checkpoint 的 config/tokenizer 快照进行配置与 CPU 文本处理检验。
