from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "reports/.matplotlib")

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from tqdm import tqdm

from src.model import TinyGRULM, TinyRewardModel
from src.tokenizer import CharTokenizer
from src.utils import moving_average, save_checkpoint


def _sequence_logprob(model: TinyGRULM, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    logits = model(ids[:, :-1])
    labels = ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    response_mask = torch.zeros_like(token_log_probs)
    response_mask[:, prompt_len - 1 :] = 1.0
    return (token_log_probs * response_mask).sum(dim=1)


def _reward_score(model: TinyRewardModel, ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    mask = (ids != pad_id).long()
    return model(ids, mask)


def train_rlhf(
    policy: TinyGRULM,
    reward_model: TinyRewardModel,
    tokenizer: CharTokenizer,
    pref_rows: list[dict[str, str]],
    steps: int = 80,
    lr: float = 8e-4,
    kl_coef: float = 0.03,
    max_new_tokens: int = 48,
) -> TinyGRULM:
    reference = deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    baseline = 0.0
    rewards: list[float] = []
    prompts = [row["prompt"] for row in pref_rows[:40]]

    for step in tqdm(range(steps), desc="RLHF"):
        prompt = prompts[step % len(prompts)]
        prompt_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long)

        with torch.no_grad():
            sampled = policy.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_id=tokenizer.eos_id,
                temperature=0.9,
                sample=True,
            )
            raw_reward = _reward_score(reward_model, sampled, tokenizer.pad_id)
            ref_logprob = _sequence_logprob(reference, sampled, prompt_ids.size(1))

        policy_logprob = _sequence_logprob(policy, sampled, prompt_ids.size(1))
        approx_kl = (policy_logprob - ref_logprob).clamp_min(0.0)
        shaped_reward = raw_reward - kl_coef * approx_kl.detach()
        reward_value = float(shaped_reward.item())
        baseline = 0.9 * baseline + 0.1 * reward_value
        advantage = torch.tensor([reward_value - baseline], dtype=torch.float)

        loss = -(advantage.detach() * policy_logprob).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        rewards.append(reward_value)

        if (step + 1) % 10 == 0:
            tqdm.write(
                f"rlhf step {step + 1}/{steps} reward={reward_value:.3f} "
                f"kl={float(approx_kl.item()):.3f} loss={float(loss.item()):.3f}"
            )

    save_checkpoint(Path("checkpoints/rlhf.pt"), policy, {"stage": "rlhf", "last_reward": rewards[-1]})
    plt.figure(figsize=(6, 3))
    plt.plot(moving_average(rewards))
    plt.title("RLHF shaped reward")
    plt.xlabel("step")
    plt.ylabel("reward")
    plt.tight_layout()
    plt.savefig("reports/rlhf_rewards.png")
    plt.close()
    return policy
