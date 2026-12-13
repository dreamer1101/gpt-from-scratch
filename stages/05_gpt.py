"""05 — 组装 GPT。

把 01–04 的零件拼起来：token 嵌入 + 位置嵌入 → N × Block → 末尾 LayerNorm
→ 线性层输出词表 logits。输入随机 id，验证形状与生成链路。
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


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        T = x.shape[1]
        att = self.query(x) @ self.key(x).transpose(-2, -1) * x.shape[-1] ** -0.5
        att = F.softmax(att.masked_fill(self.tril[:T, :T] == 0, float("-inf")), dim=-1)
        return att @ self.value(x)


class Block(nn.Module):
    def __init__(self, C, n_head, block_size):
        super().__init__()
        hs = C // n_head
        self.heads = nn.ModuleList([Head(C, hs, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(C, C, bias=False)
        self.ln1, self.ln2 = LayerNorm(C), LayerNorm(C)
        self.ffn = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, x):
        x = x + self.proj(torch.cat([h(self.ln1(x)) for h in self.heads], -1))
        return x + self.ffn(self.ln2(x))


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, C):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, C)
        self.pos = nn.Embedding(block_size, C)
        self.blocks = nn.ModuleList([Block(C, n_head, block_size) for _ in range(n_layer)])
        self.ln = LayerNorm(C)
        self.head = nn.Linear(C, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def main():
    torch.manual_seed(0)
    V, T, C = 65, 8, 16
    model = MiniGPT(V, block_size=T, n_layer=2, n_head=2, C=C)
    idx = torch.randint(0, V, (2, T), dtype=torch.long)
    print("输入 ids：", tuple(idx.shape))

    x = model.tok(idx) + model.pos(torch.arange(T))
    print("tok+pos 嵌入：", tuple(x.shape))
    for i, block in enumerate(model.blocks):
        x = block(x)
        print(f"Block {i} 输出：", tuple(x.shape))
    logits, loss = model(idx, idx)
    print("logits：", tuple(logits.shape), " loss：", round(loss.item(), 4))
    assert logits.shape == (2, T, V)

    probs = F.softmax(logits[0, -1], dim=-1)
    out = [torch.multinomial(probs, 1).item()]
    for _ in range(9):
        logits, _ = model(torch.tensor([out[-min(T, len(out)) :]]))
        probs = F.softmax(logits[0, -1], dim=-1)
        out.append(torch.multinomial(probs, 1).item())
    print("生成的 id 序列：", out)
    print("形状/生成链路验证通过。")


if __name__ == "__main__":
    main()
