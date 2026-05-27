from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    unk_token = "<unk>"

    def __init__(self, stoi: dict[str, int]):
        self.stoi = stoi
        self.itos = {idx: token for token, idx in stoi.items()}
        self.pad_id = stoi[self.pad_token]
        self.bos_id = stoi[self.bos_token]
        self.eos_id = stoi[self.eos_token]
        self.unk_id = stoi[self.unk_token]

    @classmethod
    def build(cls, texts: list[str]) -> "CharTokenizer":
        specials = [cls.pad_token, cls.bos_token, cls.eos_token, cls.unk_token]
        chars = sorted({ch for text in texts for ch in text})
        stoi = {token: idx for idx, token in enumerate(specials + chars)}
        return cls(stoi)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        chars: list[str] = []
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        for idx in ids:
            if skip_special and idx in special_ids:
                continue
            chars.append(self.itos.get(int(idx), ""))
        return "".join(chars)

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(self.stoi, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        return cls(json.loads(path.read_text(encoding="utf-8")))
