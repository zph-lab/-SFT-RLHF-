from __future__ import annotations

from pathlib import Path

import torch

from src.model import TinyGRULM, TinyRewardModel
from src.tokenizer import CharTokenizer


@torch.no_grad()
def _complete(model: TinyGRULM, tokenizer: CharTokenizer, prompt: str) -> tuple[str, torch.Tensor]:
    prompt_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long)
    full_ids = model.generate(prompt_ids, max_new_tokens=64, eos_id=tokenizer.eos_id, temperature=0.8, sample=False)
    answer_ids = full_ids[0, prompt_ids.size(1) :].tolist()
    return tokenizer.decode(answer_ids), full_ids


@torch.no_grad()
def _score(model: TinyRewardModel, ids: torch.Tensor, pad_id: int) -> float:
    return float(model(ids, (ids != pad_id).long()).item())


def evaluate_models(
    sft_model: TinyGRULM,
    rlhf_model: TinyGRULM,
    reward_model: TinyRewardModel,
    tokenizer: CharTokenizer,
    pref_rows: list[dict[str, str]],
) -> None:
    prompts = []
    for row in pref_rows:
        if row["prompt"] not in prompts:
            prompts.append(row["prompt"])
        if len(prompts) == 6:
            break

    lines = ["# Evaluation\n"]
    print("\n=== Evaluation ===")
    for prompt in prompts:
        sft_answer, sft_ids = _complete(sft_model, tokenizer, prompt)
        rlhf_answer, rlhf_ids = _complete(rlhf_model, tokenizer, prompt)
        sft_score = _score(reward_model, sft_ids, tokenizer.pad_id)
        rlhf_score = _score(reward_model, rlhf_ids, tokenizer.pad_id)
        block = (
            f"\nPrompt: {prompt}\n"
            f"SFT   [{sft_score:.3f}]: {sft_answer}\n"
            f"RLHF  [{rlhf_score:.3f}]: {rlhf_answer}\n"
        )
        print(block)
        lines.append(block)

    Path("reports/evaluation.md").write_text("\n".join(lines), encoding="utf-8")
