# 超轻量 SFT + RLHF Demo 项目说明书

## 1. 项目定位

本项目是一个从零实现的教学型 SFT + RLHF 训练 demo。它不追求模型效果，而是用普通电脑可以快速跑通的方式，完整展示大模型对齐训练中的核心工程链路：

```text
合成数据 -> SFT 监督微调 -> Reward Model 偏好建模 -> RLHF 策略优化 -> 输出评估
```

项目不依赖 Hugging Face `transformers` 或 `trl`，也不下载外部数据集。核心目标是帮助学习者理解 SFT 与 RLHF 的数据形态、训练目标、loss 设计、模型保存和评估流程。

## 2. 技术目标

- 在 CPU 环境下快速跑通完整训练闭环。
- 用尽量少的依赖实现核心训练逻辑。
- 将 SFT、Reward Model、RLHF 三个阶段拆成独立脚本，便于阅读和面试讲解。
- 使用合成玩具数据，避免网络、数据版权和硬件门槛。
- 生成 loss 曲线、checkpoint 和评估报告，形成可观察的训练结果。

## 3. 环境与依赖

推荐 Python 3.11 或 3.12。当前代码也已在 Python 3.13 环境下完成基础验证。

依赖文件：

```text
requirements.txt
```

主要依赖：

- `torch`：模型定义与训练。
- `tqdm`：训练进度显示。
- `matplotlib`：保存训练曲线。

安装方式：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 4. 项目结构

```text
.
├── run_demo.py              # 一键运行入口
├── requirements.txt         # Python 依赖
├── README.md                # 快速说明
├── PROJECT_SPEC.md          # 项目说明书
└── src/
    ├── data.py              # 合成 SFT 和 preference 数据
    ├── tokenizer.py         # 字符级 tokenizer
    ├── model.py             # TinyGRULM 和 TinyRewardModel
    ├── train_sft.py         # SFT 训练逻辑
    ├── train_reward.py      # Reward Model 训练逻辑
    ├── train_rlhf.py        # RLHF 训练逻辑
    ├── evaluate.py          # 输出对比与 reward 评分
    └── utils.py             # 通用工具
```

运行后会生成以下目录，但这些目录不纳入 Git：

```text
data/          # 自动生成的数据集
checkpoints/   # 模型权重和 tokenizer
reports/       # loss 曲线和评估报告
```

## 5. 训练流程设计

### 5.1 数据生成

`src/data.py` 会生成两类数据：

- SFT 数据：`prompt + answer`
- 偏好数据：`prompt + chosen + rejected`

SFT 数据用于让模型模仿标准答案。偏好数据用于让 Reward Model 学习同一个问题下哪个回答更好。

### 5.2 Tokenizer

`src/tokenizer.py` 实现字符级 tokenizer。真实大模型通常使用 BPE 或 SentencePiece，本项目使用字符级 tokenizer 是为了避免外部词表依赖，让 demo 更容易跑通。

### 5.3 Policy Model

`src/model.py` 中的 `TinyGRULM` 是一个 tiny causal language model。它输入已有 token，预测下一个 token，并支持自回归生成。

它在项目中承担两个角色：

- SFT 阶段被训练成初始 assistant policy。
- RLHF 阶段作为可优化 policy 继续训练。

### 5.4 SFT 阶段

`src/train_sft.py` 实现监督微调。

核心逻辑：

```text
输入：prompt + answer
目标：只对 answer 部分计算 causal LM cross entropy
```

prompt 部分的 loss mask 为 0，answer 部分的 loss mask 为 1。这样模型学习的是“看到用户输入后如何回答”，而不是学习复述用户输入。

输出：

```text
checkpoints/sft.pt
reports/sft_loss.png
```

### 5.5 Reward Model 阶段

`src/train_reward.py` 实现偏好奖励模型训练。

Reward Model 输入完整的 `prompt + answer`，输出一个标量分数。训练目标是让 chosen 的分数高于 rejected：

```text
loss = -log sigmoid(reward(chosen) - reward(rejected))
```

输出：

```text
checkpoints/reward.pt
reports/reward_loss.png
```

### 5.6 RLHF 阶段

`src/train_rlhf.py` 实现轻量 PPO/REINFORCE 风格的 RLHF。

核心步骤：

```text
1. 从 SFT 模型出发，得到可训练 policy。
2. 冻结一份 SFT reference model。
3. policy 根据 prompt 采样生成 answer。
4. Reward Model 给生成结果打分。
5. 计算 policy 和 reference 的近似 KL。
6. 使用 reward - KL penalty 得到 shaped reward。
7. 用 policy gradient 更新 policy。
```

KL penalty 用于限制 policy 不要为了刷 reward 过度偏离原始 SFT 模型。

输出：

```text
checkpoints/rlhf.pt
reports/rlhf_rewards.png
```

### 5.7 评估阶段

`src/evaluate.py` 会使用相同 prompt 分别让 SFT 模型和 RLHF 模型生成回答，并调用 Reward Model 评分。

输出：

```text
reports/evaluation.md
```

## 6. 使用方式

环境检查：

```bash
python run_demo.py --dry-run
```

完整训练：

```bash
python run_demo.py
```

快速 smoke test：

```bash
python run_demo.py --sft-epochs 1 --reward-epochs 1 --rlhf-steps 2
```

## 7. 验收标准

项目满足以下条件即可认为运行成功：

- `--dry-run` 能输出 tokenizer 词表大小、LM logits shape 和 reward shape。
- SFT 训练能看到 loss 下降，并生成 `checkpoints/sft.pt`。
- Reward Model 训练能看到 chosen/rejected 判断准确率，并生成 `checkpoints/reward.pt`。
- RLHF 训练能输出 reward、KL 和 loss，并生成 `checkpoints/rlhf.pt`。
- `reports/evaluation.md` 能展示 SFT 与 RLHF 的输出对比。

## 8. Git 管理策略

纳入 Git 的内容：

- 源码文件
- README
- 项目说明书
- 依赖文件
- `.gitignore`

不纳入 Git 的内容：

- 自动生成的数据集
- 模型 checkpoint
- 训练曲线和评估报告
- Python 缓存
- 虚拟环境
- 编辑器和系统临时文件

这些排除规则写在 `.gitignore` 中。

## 9. 局限性

- 模型是 toy-size GRU，不代表真实 LLM 的效果。
- 数据是合成玩具数据，不覆盖真实复杂任务。
- RLHF 是教学版实现，保留核心思想，但没有完整工业级 PPO 的全部细节。
- Reward Model 很小，容易过拟合；它用于理解流程，而不是作为真实偏好评估器。

## 10. 面试讲解建议

可以按以下顺序讲：

```text
SFT 让模型学会模仿高质量回答；
Reward Model 学会判断哪个回答更符合偏好；
RLHF 用 Reward Model 的分数继续优化 policy；
KL penalty 防止 policy 偏离 SFT 模型太远；
最终用同一批 prompt 对比 SFT 和 RLHF 输出。
```

这正是本项目的代码结构：`train_sft.py`、`train_reward.py`、`train_rlhf.py` 和 `evaluate.py` 分别对应完整训练链路中的关键阶段。
