from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TinyGRULM(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int = 96, num_layers: int = 1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed(input_ids)
        out, _ = self.gru(x, hidden)
        return self.lm_head(out)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
        temperature: float = 0.9,
        sample: bool = True,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self(ids)[:, -1, :] / max(temperature, 1e-6)
            probs = F.softmax(logits, dim=-1)
            if sample:
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                next_id = probs.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
            if int(next_id.item()) == eos_id:
                break
        return ids


class TinyRewardModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int = 96, num_layers: int = 1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.reward_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        out, _ = self.gru(x)
        lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last_hidden = out[batch_idx, lengths]
        return self.reward_head(last_hidden).squeeze(-1)
