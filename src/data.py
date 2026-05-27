from __future__ import annotations

import random
from pathlib import Path

from src.utils import write_jsonl


TOPICS = [
    ("Python", "Python is a programming language."),
    ("SFT", "SFT teaches a model by imitating good answers."),
    ("RLHF", "RLHF improves a model with preference rewards."),
    ("Reward Model", "A reward model scores answers by preference."),
    ("Tokenizer", "A tokenizer converts text into ids."),
]

USER_REQUESTS = [
    ("i need help with my code", "Sure, I can help. Please share the error and the code snippet."),
    ("this answer is wrong", "Thanks for pointing that out. I will re-check the reasoning carefully."),
    ("explain it again", "Of course. I will explain it in a shorter and clearer way."),
    ("make a study plan", "Sure. I will make a simple plan with clear daily steps."),
    ("summarize this idea", "Sure. Here is a concise summary of the main idea."),
]

BAD_ANSWERS = [
    "No.",
    "I do not care.",
    "This is obviously easy.",
    "Maybe. Whatever.",
    "You should already know this.",
]


def _make_prompt(task: str, text: str) -> str:
    return f"User: {task}: {text}\nAssistant:"


def build_datasets(seed: int = 7, n_repeat: int = 12) -> tuple[Path, Path]:
    rng = random.Random(seed)
    sft_rows: list[dict[str, str]] = []
    pref_rows: list[dict[str, str]] = []

    for _ in range(n_repeat):
        for topic, fact in TOPICS:
            prompt = _make_prompt("answer briefly", f"What is {topic}?")
            answer = f" {fact}"
            rejected = f" {rng.choice(BAD_ANSWERS)}"
            sft_rows.append({"prompt": prompt, "answer": answer})
            pref_rows.append({"prompt": prompt, "chosen": answer, "rejected": rejected})

        for raw, polite in USER_REQUESTS:
            prompt = _make_prompt("reply politely", raw)
            answer = f" {polite}"
            rejected = f" {rng.choice(BAD_ANSWERS)}"
            sft_rows.append({"prompt": prompt, "answer": answer})
            pref_rows.append({"prompt": prompt, "chosen": answer, "rejected": rejected})

        for raw, rewrite in [
            ("bad model", "The model needs improvement."),
            ("terrible result", "The result has clear issues."),
            ("stupid bug", "There is a bug that we should fix."),
            ("useless output", "The output is not useful yet."),
        ]:
            prompt = _make_prompt("rewrite professionally", raw)
            answer = f" {rewrite}"
            rejected = f" {raw}!!!"
            sft_rows.append({"prompt": prompt, "answer": answer})
            pref_rows.append({"prompt": prompt, "chosen": answer, "rejected": rejected})

    rng.shuffle(sft_rows)
    rng.shuffle(pref_rows)

    sft_path = Path("data/sft.jsonl")
    pref_path = Path("data/preferences.jsonl")
    write_jsonl(sft_path, sft_rows)
    write_jsonl(pref_path, pref_rows)
    return sft_path, pref_path
