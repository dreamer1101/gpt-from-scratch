"""字符级 tokenizer：tiny Shakespeare 的 vocab 为 65。"""
from pathlib import Path


class CharTokenizer:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[c] for c in text]
        except KeyError as exc:
            raise ValueError(f"字符 {exc.args[0]!r} 不在词表中") from None

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    @classmethod
    def from_file(cls, path: str = "input.txt") -> "CharTokenizer":
        return cls(Path(path).read_text(encoding="utf-8"))
