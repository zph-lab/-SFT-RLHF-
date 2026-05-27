from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from src.data import build_datasets
from src.evaluate import evaluate_models
from src.model import TinyGRULM, TinyRewardModel
from src.tokenizer import CharTokenizer
from src.train_reward import train_reward_model
from src.train_rlhf import train_rlhf
from src.train_sft import train_sft
from src.utils import ensure_dirs, load_jsonl, save_checkpoint, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny SFT + RLHF demo.")
    parser.add_argument("--dry-run", action="store_true", help="Only validate data/model wiring.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sft-epochs", type=int, default=16)
    parser.add_argument("--reward-epochs", type=int, default=12)
    parser.add_argument("--rlhf-steps", type=int, default=80)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs()

    sft_path, pref_path = build_datasets(seed=args.seed)
    sft_rows = load_jsonl(sft_path)
    pref_rows = load_jsonl(pref_path)

    texts = []
    for row in sft_rows:
        texts.extend([row["prompt"], row["answer"]])
    for row in pref_rows:
        texts.extend([row["prompt"], row["chosen"], row["rejected"]])

    tokenizer = CharTokenizer.build(texts)
    tokenizer.save(Path("checkpoints/tokenizer.json"))

    lm = TinyGRULM(vocab_size=tokenizer.vocab_size)
    reward_model = TinyRewardModel(vocab_size=tokenizer.vocab_size)
    save_checkpoint(Path("checkpoints/base.pt"), lm, {"stage": "base"})

    if args.dry_run:
        sample = tokenizer.encode(sft_rows[0]["prompt"] + sft_rows[0]["answer"], add_bos=True, add_eos=True)
        input_ids = torch.tensor([sample[:-1]], dtype=torch.long)
        logits = lm(input_ids)
        score = reward_model(input_ids, torch.ones_like(input_ids))
        print("dry-run ok")
        print(f"sft examples: {len(sft_rows)} preference examples: {len(pref_rows)}")
        print(f"vocab size: {tokenizer.vocab_size}")
        print(f"lm logits shape: {tuple(logits.shape)} reward shape: {tuple(score.shape)}")
        return

    sft_model = train_sft(lm, tokenizer, sft_rows, epochs=args.sft_epochs)
    sft_eval_model = deepcopy(sft_model).eval()
    reward_model = train_reward_model(reward_model, tokenizer, pref_rows, epochs=args.reward_epochs)
    rlhf_model = train_rlhf(sft_model, reward_model, tokenizer, pref_rows, steps=args.rlhf_steps)
    evaluate_models(sft_eval_model, rlhf_model, reward_model, tokenizer, pref_rows)


if __name__ == "__main__":
    main()
