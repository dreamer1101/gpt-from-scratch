"""02 — 手写单头 self-attention。

核心公式：out = softmax(QKᵀ/√d + mask) · V。
mask 是下三角：位置 t 只能看到 ≤t 的 token，这是 GPT「只能向后生成」的根源。
"""
import torch
import torch.nn.functional as F


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """q/k/v: [B,T,d]。返回 (out [B,T,d], att [B,T,T])。"""
    T, d = q.shape[-2], q.shape[-1]
    att = q @ k.transpose(-2, -1) * (d ** -0.5)  # 相似度打分
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    att = att.masked_fill(~mask, float("-inf"))  # 未来位置 → -inf
    att = F.softmax(att, dim=-1)  # 每行归一化
    return att @ v, att


def main():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 6, 4) for _ in range(3))
    out, att = causal_attention(q, k, v)

    print("注意力矩阵（上三角应为 0）：")
    print(torch.round(att[0], decimals=2))
    print("输出形状：", tuple(out.shape))

    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert att[0][upper].abs().max().item() == 0.0, "未来位置权重必须为 0"
    assert torch.allclose(att[0].sum(-1), torch.ones(6), atol=1e-5), "每行权重和为 1"

    v2 = v.clone()
    v2[:, 4:] += 100.0  # 只改未来位置的 value
    out2, _ = causal_attention(q, k, v2)
    assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-5), "过去输出不受未来影响"
    print("因果性验证通过：修改未来 token 不改变过去位置的输出。")


if __name__ == "__main__":
    main()
