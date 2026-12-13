"""04 — LayerNorm + FFN + 残差：一个 Transformer block 的三大件。

pre-LN 结构：x = x + Attn(LN(x))；x = x + FFN(LN(x))。
残差是深层网络能训起来的关键：梯度可以沿 x = x + f(x) 直接回传。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class SingleHead(nn.Module):
    """单头、输出保持 C 维，便于单独观察残差与 FFN。"""

    def __init__(self, C: int):
        super().__init__()
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)

    def forward(self, x):
        T = x.shape[1]
        att = self.q(x) @ self.k(x).transpose(-2, -1) * x.shape[-1] ** -0.5
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        att = F.softmax(att.masked_fill(~mask, float("-inf")), dim=-1)
        return att @ self.v(x)


class FeedForward(nn.Module):
    def __init__(self, C: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, C: int):
        super().__init__()
        self.ln1 = LayerNorm(C)
        self.attn = SingleHead(C)
        self.ln2 = LayerNorm(C)
        self.ffn = FeedForward(C)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # 残差 1
        return x + self.ffn(self.ln2(x))  # 残差 2


def main():
    torch.manual_seed(0)
    C = 8
    block = Block(C).eval()
    x = torch.randn(2, 4, C)

    with torch.no_grad():
        block.zero_grad()
        for p in block.parameters():
            p.zero_()
        assert torch.allclose(block(x), x), "参数全零时残差应直通（输出 = 输入）"
    ln = LayerNorm(C)(x)
    print("LN 统计量：均值", round(ln[0, 0].mean().item(), 6),
          "方差", round(ln[0, 0].var(unbiased=False).item(), 6))

    block = Block(C)
    out = block(x)
    out.sum().backward()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"{name} 没有梯度"
    print("残差直通与梯度回传验证通过。")


if __name__ == "__main__":
    main()
