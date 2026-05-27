from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "reports/.matplotlib")

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from src.model import TinyGRULM
from src.tokenizer import CharTokenizer
from src.utils import moving_average, save_checkpoint


def _encode_sft(row: dict[str, str], tokenizer: CharTokenizer) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prompt_ids = tokenizer.encode(row["prompt"], add_bos=True)
    answer_ids = tokenizer.encode(row["answer"], add_eos=True)
    full = prompt_ids + answer_ids
    input_ids = torch.tensor(full[:-1], dtype=torch.long)
    labels = torch.tensor(full[1:], dtype=torch.long)
    loss_mask = torch.zeros_like(labels, dtype=torch.float)
    first_answer_label = len(prompt_ids) - 1
    loss_mask[first_answer_label:] = 1.0
    return input_ids, labels, loss_mask


def _batch(items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], pad_id: int):
    input_ids, labels, masks = zip(*items)
    return (
        pad_sequence(input_ids, batch_first=True, padding_value=pad_id),
        pad_sequence(labels, batch_first=True, padding_value=pad_id),
        pad_sequence(masks, batch_first=True, padding_value=0.0),
    )


def train_sft(
    model: TinyGRULM,
    tokenizer: CharTokenizer,
    rows: list[dict[str, str]],
    epochs: int = 16,
    batch_size: int = 16,
    lr: float = 3e-3,
) -> TinyGRULM:
    encoded = [_encode_sft(row, tokenizer) for row in rows]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    model.train()

    for epoch in tqdm(range(epochs), desc="SFT"):
        order = torch.randperm(len(encoded)).tolist()
        for start in range(0, len(order), batch_size):
            batch_items = [encoded[i] for i in order[start : start + batch_size]]
            input_ids, labels, loss_mask = _batch(batch_items, tokenizer.pad_id)
            logits = model(input_ids)
            token_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none")
            token_loss = token_loss.reshape_as(labels)
            loss = (token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        tqdm.write(f"sft epoch {epoch + 1}/{epochs} loss={losses[-1]:.4f}")

    save_checkpoint(Path("checkpoints/sft.pt"), model, {"stage": "sft", "loss": losses[-1]})
    plt.figure(figsize=(6, 3))
    plt.plot(moving_average(losses))
    plt.title("SFT loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig("reports/sft_loss.png")
    plt.close()
    return model
