"""03 — 多头注意力。

把 C 维切成 n_head 份，每份独立做 attention，最后拼回 C 维再过输出投影。
好处：不同头可以在不同子空间关注不同模式（语法、位置、指代……）。
"""
import torch
import torch.nn.functional as F


def causal_attention(q, k, v):
    """同 02：单头因果注意力，[B,T,d] -> [B,T,d]。"""
    T, d = q.shape[-2], q.shape[-1]
    att = q @ k.transpose(-2, -1) * (d ** -0.5)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    att = F.softmax(att.masked_fill(~mask, float("-inf")), dim=-1)
    return att @ v, att


def multi_head(x, Wq, Wk, Wv, Wproj, n_head):
    """x: [B,T,C]；四个权重: [C,C]。返回 (out [B,T,C], att [B,n_head,T,T])。"""
    B, T, C = x.shape
    hs = C // n_head

    def split(w):
        return (x @ w).view(B, T, n_head, hs).transpose(1, 2)  # [B,n_head,T,hs]

    q, k, v = split(Wq), split(Wk), split(Wv)
    out, att = causal_attention(q, k, v)  # [B,n_head,T,hs]
    out = out.transpose(1, 2).contiguous().view(B, T, C)  # 拼接各头
    return out @ Wproj, att


def main():
    torch.manual_seed(0)
    B, T, C, n_head = 2, 6, 16, 4
    x = torch.randn(B, T, C)
    weights = [torch.randn(C, C) * 0.2 for _ in range(4)]
    out, att = multi_head(x, *weights, n_head=n_head)

    print("每个头的注意力形状：", tuple(att.shape), "→ [B, n_head, T, T]")
    assert out.shape == (B, T, C), "拼接后必须回到 C 维"
    assert att.shape == (B, n_head, T, T)
    assert not torch.allclose(att[:, 0], att[:, 1]), "不同头的注意力应不同"
    print("多头形状与独立性验证通过。")


if __name__ == "__main__":
    main()
