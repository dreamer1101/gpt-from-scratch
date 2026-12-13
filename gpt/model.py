"""手写 GPT 组件：LayerNorm / 单头注意力 / 多头注意力 / FFN / Block / GPT。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt.config import GPTConfig


class LayerNorm(nn.Module):
    """沿最后一维归一化，再乘 gamma、加 beta（不调用 nn.LayerNorm）。"""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class Head(nn.Module):
    """单头自注意力：q·kᵀ/√d → 因果 mask → softmax → 加权求和 v。"""

    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float,
        bias: bool = False,
    ):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=bias)
        self.query = nn.Linear(n_embd, head_size, bias=bias)
        self.value = nn.Linear(n_embd, head_size, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size)), persistent=False
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, _ = x.shape
        q = self.query(x)  # [B,T,hs]
        k = self.key(x)
        v = self.value(x)
        scale = k.shape[-1] ** -0.5
        att = q @ k.transpose(-2, -1) * scale  # [B,T,T]
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        weights = att
        out = self.dropout(att) @ v
        return (out, weights) if return_attn else out
