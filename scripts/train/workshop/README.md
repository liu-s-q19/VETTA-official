# WebShop 训练入口

目录名按约定使用 `workshop/`；脚本实际选择 `DATASET=webshop`。每个脚本调用 `../qwen25_1_5b/` 下的同名方法入口，使用本地 Qwen2.5-1.5B-Instruct。默认训练 **375 次更新**，即该目录原有 250 步配方的 1.5 倍；可用 `TOTAL_TRAINING_STEPS` 覆盖。

从仓库根目录选择一个方法直接运行，例如：

```bash
./scripts/train/workshop/vetta.sh
./scripts/train/workshop/ppo.sh
./scripts/train/workshop/token_ppo.sh
./scripts/train/workshop/token_ppo_shared.sh
./scripts/train/workshop/token_ppo_shared_grad.sh
./scripts/train/workshop/turn_ppo.sh
./scripts/train/workshop/turn_ppo_shared.sh
./scripts/train/workshop/turn_ppo_shared_grad.sh
./scripts/train/workshop/turn_ppo_cost.sh
./scripts/train/workshop/gigpo.sh
./scripts/train/workshop/grpo.sh
```

以上是备选入口，同一组 GPU 上一次运行一个。训练前可用 `MODE=config ./scripts/train/workshop/token_ppo_shared.sh` 预览配置，不会启动 Ray。默认模型目录、数据根目录和多节点设置由 `scripts/train/base.sh` 统一提供；也可用 `STUDENT_MODEL`、`DATA_ROOT`、`DATA` 等环境变量覆盖。

WebShop 参数来自 `configs/release/common.yaml` 和 `configs/release/webshop.yaml`。环境包含 1000 个商品，最多交互 15 个 turn，每次更新默认采样 128 条轨迹。PPO 类方法的 mini-batch 为 64，GiGPO/GRPO 为 16 个任务各采样 8 条轨迹。训练清单默认 128 行，PPO 类方法每个 epoch 更新一次，GiGPO/GRPO 每个 epoch 更新八次。配置解析器会根据最终的 `trainer.total_training_steps` 提高默认 epoch 上限，保证训练能够到达指定更新步数，显式设置 `trainer.total_epochs` 时采用用户设置。默认 375 次更新，每 15 步验证并保存，共 25 次（包含第 375 步），训练开始前不验证。监控验证使用 128 个任务，正式端点评测仍使用 Fixed500，训练步数变化不会改变任务索引。

输出使用 `webshop` 项目名，与 ALFWorld 分开：checkpoint 为 `ckpts/webshop/<方法>_qwen25_1.5b/`，TensorBoard 为 `tensorboard_log/webshop/<方法>_qwen25_1.5b/`，控制台和配置为 `vetta-work/runs/webshop/<方法>_qwen25_1.5b/<RUN_ID>/`。重复运行会按原方法的规则从 `latest` 继续。共享 value head 随 actor checkpoint 保存。完整训练和评测由用户在正式 8/16 卡资源上执行。
