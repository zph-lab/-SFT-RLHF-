from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "reports/.matplotlib")

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from src.model import TinyRewardModel
from src.tokenizer import CharTokenizer
from src.utils import moving_average, save_checkpoint


def _encode(text: str, tokenizer: CharTokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text, add_bos=True, add_eos=True), dtype=torch.long)


def _pad(seqs: list[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
    mask = (ids != pad_id).long()
    return ids, mask


def train_reward_model(
    model: TinyRewardModel,
    tokenizer: CharTokenizer,
    rows: list[dict[str, str]],
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 3e-3,
) -> TinyRewardModel:
    pairs = [
        (_encode(row["prompt"] + row["chosen"], tokenizer), _encode(row["prompt"] + row["rejected"], tokenizer))
        for row in rows
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    model.train()

    for epoch in tqdm(range(epochs), desc="Reward"):
        order = torch.randperm(len(pairs)).tolist()
        correct = 0
        total = 0
        for start in range(0, len(order), batch_size):
            batch_pairs = [pairs[i] for i in order[start : start + batch_size]]
            chosen_ids, chosen_mask = _pad([p[0] for p in batch_pairs], tokenizer.pad_id)
            rejected_ids, rejected_mask = _pad([p[1] for p in batch_pairs], tokenizer.pad_id)
            chosen_reward = model(chosen_ids, chosen_mask)
            rejected_reward = model(rejected_ids, rejected_mask)
            loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            correct += int((chosen_reward.detach() > rejected_reward.detach()).sum().item())
            total += len(batch_pairs)
        tqdm.write(f"reward epoch {epoch + 1}/{epochs} loss={losses[-1]:.4f} acc={correct / total:.2%}")

    save_checkpoint(Path("checkpoints/reward.pt"), model, {"stage": "reward", "loss": losses[-1]})
    plt.figure(figsize=(6, 3))
    plt.plot(moving_average(losses))
    plt.title("Reward model loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig("reports/reward_loss.png")
    plt.close()
    return model
