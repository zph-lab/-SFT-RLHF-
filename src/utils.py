from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch


DATA_DIR = Path("data")
CKPT_DIR = Path("checkpoints")
REPORT_DIR = Path("reports")


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_checkpoint(path: Path, model: torch.nn.Module, meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta or {}}, path)


def moving_average(values: list[float], beta: float = 0.9) -> list[float]:
    out: list[float] = []
    avg = 0.0
    for i, value in enumerate(values):
        avg = beta * avg + (1 - beta) * value
        corrected = avg / (1 - beta ** (i + 1))
        out.append(corrected)
    return out
