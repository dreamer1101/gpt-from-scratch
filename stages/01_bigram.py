"""01 — bigram 语言模型：语言模型的本质是「给定前文，预测下一个字符」。

零初始化时输出均匀分布，loss 恰为 ln(V)；训练后 loss 下降，说明模型学到了
字符之间的转移概率。这个基线告诉你：后面所有复杂的 Transformer 都在做同一件事。
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
text = Path("input.txt").read_text(encoding="utf-8")
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
V = len(chars)
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
train_data, val_data = data[: int(len(data) * 0.9)], data[int(len(data) * 0.9) :]


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)  # 每个字一个 logits 向量
        nn.init.zeros_(self.table.weight)

    def forward(self, idx, targets=None):
        logits = self.table(idx)  # [B,T,V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss


def get_batch(split: str, block_size: int = 8, batch_size: int = 32):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])
    return x, y


def mean_loss(model, split: str, iters: int = 20) -> float:
    model.eval()
    with torch.no_grad():
        return sum(model(*get_batch(split))[1].item() for _ in range(iters)) / iters


def main():
    model = BigramLM(V)
    loss0 = mean_loss(model, "train", 1)
    print(f"初始 loss = {loss0:.4f}，理论值 ln(V) = {math.log(V):.4f}")
    assert abs(loss0 - math.log(V)) < 1e-3, "零初始化时应等于均匀分布的交叉熵"

    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    for step in range(300):
        _, loss = model(*get_batch("train"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"step {step:3d}  loss {loss.item():.4f}")

    print(
        f"训练后 train loss = {mean_loss(model, 'train'):.4f}，"
        f"val loss = {mean_loss(model, 'val'):.4f}"
    )
    assert mean_loss(model, "val") < math.log(V) - 0.5, "300 步后 loss 应明显下降"

    idx = torch.tensor([[stoi[" "]]])
    out = []
    for _ in range(80):
        logits, _ = model(idx[:, -1:])
        nxt = torch.multinomial(F.softmax(logits[0, -1], dim=-1), 1).item()
        out.append(itos[nxt])
        idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
    print("bigram 采样：" + "".join(out).replace("\n", "\\n"))


if __name__ == "__main__":
    main()
