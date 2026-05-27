# Tiny SFT + RLHF Demo

这是一个从零实现的超轻量教学 demo，用普通 CPU 跑通：

1. 生成玩具 instruction / preference 数据
2. 训练 tiny GRU causal language model 做 SFT
3. 训练 reward model 学习 chosen > rejected
4. 用 PPO 风格的轻量 RLHF 继续优化 SFT policy
5. 对比 SFT 与 RLHF 的输出和 reward 分数

项目不依赖 Hugging Face `transformers` / `trl`，也不下载外部数据集。目标是熟悉 SFT 和 RLHF 的完整编程思路，而不是训练强模型。

## Environment

建议使用 Python 3.11 或 3.12：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

当前 demo 只需要 PyTorch、tqdm、matplotlib。没有 GPU 也可以运行。

## Quick Start

先做环境和模型前向检查：

```bash
python run_demo.py --dry-run
```

一键跑完整流程：

```bash
python run_demo.py
```

默认会生成：

- `data/sft.jsonl`
- `data/preferences.jsonl`
- `checkpoints/base.pt`
- `checkpoints/sft.pt`
- `checkpoints/reward.pt`
- `checkpoints/rlhf.pt`
- `reports/sft_loss.png`
- `reports/reward_loss.png`
- `reports/rlhf_rewards.png`

## What To Read First

- `src/train_sft.py`：SFT 的核心是 causal LM loss，并且只对 assistant answer 部分计算 loss。
- `src/train_reward.py`：Reward Model 的核心是 pairwise ranking loss，让 chosen 的分数高于 rejected。
- `src/train_rlhf.py`：RLHF 的核心是从 policy 采样回答，用 reward model 打分，再加 KL penalty 约束 policy 不要偏离 frozen reference model。

## Key Ideas

### SFT

SFT 数据是：

```json
{"prompt": "User: ...\nAssistant:", "answer": " ..."}
```

训练时把 `prompt + answer` 拼成一段 causal LM 序列，但 prompt token 的 loss mask 为 0，只让模型学习 assistant answer。

### Reward Model

偏好数据是：

```json
{"prompt": "...", "chosen": "更好的回答", "rejected": "更差的回答"}
```

Reward Model 输出一个标量分数，loss 是：

```text
-log sigmoid(reward(chosen) - reward(rejected))
```

### RLHF

本 demo 使用教学版 PPO/REINFORCE：

```text
reward = reward_model(prompt + sampled_answer) - kl_coef * KL(policy || reference)
loss = -advantage * logprob(sampled_answer)
```

其中 reference model 是冻结的 SFT 模型，用来防止 RLHF 后的 policy 为了刷 reward 过度漂移。

## Notes

这是玩具级 demo。你应该观察训练流程、数据流、loss 和日志，而不是期待输出质量达到真实 LLM 水平。
