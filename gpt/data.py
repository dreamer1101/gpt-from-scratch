"""tiny Shakespeare 语料下载、划分与 batch 取样。"""
import urllib.request
from pathlib import Path

import torch

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)
DEFAULT_PATH = Path("input.txt")


def download_if_missing(path: Path = DEFAULT_PATH) -> Path:
    if path.exists():
        return path
    try:
        with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
            text = resp.read().decode("utf-8")
    except Exception as exc:
        raise RuntimeError(
            f"下载 tiny Shakespeare 失败：{exc}\n"
            f"请手动下载 {DATA_URL} 并保存为 {path.resolve()}"
        ) from exc
    path.write_text(text, encoding="utf-8")
    return path


def read_text(path: Path = DEFAULT_PATH) -> str:
    return download_if_missing(path).read_text(encoding="utf-8")


def split_text(text: str, val_ratio: float = 0.1) -> tuple[str, str]:
    n = int(len(text) * (1 - val_ratio))
    return text[:n], text[n:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    ix = torch.randint(max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    print(download_if_missing().resolve())
