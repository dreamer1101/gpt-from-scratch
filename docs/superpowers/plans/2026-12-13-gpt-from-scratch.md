# 从零实现 GPT（tiny Shakespeare）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零手写一个 decoder-only Transformer，在 tiny Shakespeare 字符级语料上训练到 val loss ≤ 1.6，并能生成莎剧风格文本；配套教学脚本、测试与中文文档。

**Architecture:** 正式实现放在 `gpt/` 包（tokenizer / data / config / model / train / sample），核心层全部手写；`stages/` 下是 5 个自包含的教学脚本，用断言展示每个概念；`tests/` 用 pytest 验证形状、因果性、数值等价与训练能力。

**Tech Stack:** Python 3.12.8、PyTorch 2.5.1+cu121（RTX 3080 10GB）、matplotlib 3.11.2、pytest 9.2.0。

**Spec:** `docs/superpowers/specs/2026-12-13-gpt-from-scratch-design.md`

## Global Constraints

- 运行环境：Windows + RTX 3080 10GB，Python 3.12.8，PyTorch 2.5.1+cu121（CUDA 可用）。
- 依赖只允许：`torch`、`numpy`、`matplotlib`、`pytest`，其余用标准库。
- 禁止使用 `nn.MultiheadAttention`、`nn.Transformer*`、`nn.LayerNorm`、`transformers` 库；LayerNorm、attention、mask、FFN、位置编码、损失与训练循环必须手写。
- 训练配置固定：6 层 / 6 头 / 384 维 / block_size 256 / batch 64 / dropout 0.1 / AdamW lr 3e-4 betas(0.9,0.95) / weight_decay 0.1 / warmup 200 / cosine 衰减到 lr/10 / grad clip 1.0 / 3000 步 / bf16 autocast。
- 模型参数量必须在 10M–11M（权重共享后约 10.75M）；初始 loss 与 ln(65) 相差 < 0.25。
- 所有测试固定 `torch.manual_seed`，避免随机性导致抖动；涉及 dropout 的对比测试用 `model.eval()` 或 `dropout=0.0`。
- 每个任务结束必须 `git commit`；命令都在 `gpt-from-scratch/` 目录下执行。
- 文件大小：`stages/*.py` ≤ 120 行；`gpt/model.py` 只放模型组件，训练逻辑不进 model.py。
- 文档与注释用中文；变量/函数名用英文。

---

### Task 1: 项目骨架 + 语料 + tokenizer + data

**Files:**
- Create: `.gitignore`
- Create: `gpt/__init__.py`
- Create: `gpt/tokenizer.py`
- Create: `gpt/data.py`
- Create: `tests/conftest.py`
- Create: `tests/test_tokenizer.py`
- Create: `tests/test_data.py`
- Create: `input.txt`（运行下载命令生成，体积约 1.1MB，需要入库）

**Interfaces:**
- Consumes: 无
- Produces:
  - `CharTokenizer(text: str)`；属性 `chars: list[str]`、`vocab_size: int`；方法 `encode(str) -> list[int]`、`decode(ids) -> str`、类方法 `from_file(path="input.txt") -> CharTokenizer`
  - `gpt.data.read_text(path="input.txt") -> str`
  - `gpt.data.split_text(text, val_ratio=0.1) -> tuple[str, str]`
  - `gpt.data.get_batch(data: Tensor, block_size, batch_size, device="cpu") -> tuple[Tensor, Tensor]`，形状均为 `[B, T]`，`y` 是 `x` 右移一位

- [ ] **Step 1: 创建骨架与下载语料**

`.gitignore`：

```gitignore
__pycache__/
*.pyc
.pytest_cache/
ckpt/
```

`gpt/__init__.py`：

```python
"""从零实现的 GPT 包。"""
```

`tests/conftest.py`：

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

运行下载命令（在 `gpt-from-scratch/` 下）：

```bash
python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', 'input.txt')"
python -c "t=open('input.txt', encoding='utf-8').read(); print(len(t), len(sorted(set(t))))"
```

预期输出：约 1115394 个字符，vocab 65。

- [ ] **Step 2: 写失败的测试**

`tests/test_tokenizer.py`：

```python
import pytest

from gpt.tokenizer import CharTokenizer


def test_vocab_size_is_65():
    tok = CharTokenizer.from_file()
    assert tok.vocab_size == 65


def test_roundtrip():
    tok = CharTokenizer.from_file()
    text = "ROMEO:\nHello, world!  "
    assert tok.decode(tok.encode(text)) == text


def test_unknown_char_raises():
    tok = CharTokenizer.from_file()
    with pytest.raises(ValueError, match="不在词表"):
        tok.encode("中文")
```

`tests/test_data.py`：

```python
import torch

from gpt.data import get_batch, split_text


def test_split_ratio():
    train, val = split_text("a" * 1000)
    assert len(train) == 900
    assert len(val) == 100


def test_get_batch_shapes_and_shift():
    torch.manual_seed(0)
    data = torch.arange(1000, dtype=torch.long)
    x, y = get_batch(data, block_size=16, batch_size=8)
    assert x.shape == (8, 16)
    assert y.shape == (8, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])
```

- [ ] **Step 3: 运行测试，确认失败**

```bash
python -m pytest tests/test_tokenizer.py tests/test_data.py -v
```

预期：`ModuleNotFoundError: No module named 'gpt.tokenizer'`（或 `gpt.data`）。

- [ ] **Step 4: 实现 tokenizer 与 data**

`gpt/tokenizer.py`：

```python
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
```

`gpt/data.py`：

```python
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
```

- [ ] **Step 5: 运行测试，确认通过**

```bash
python -m pytest tests/test_tokenizer.py tests/test_data.py -v
```

预期：4 passed。

- [ ] **Step 6: 提交**

```bash
git add .gitignore gpt/__init__.py gpt/tokenizer.py gpt/data.py tests/conftest.py tests/test_tokenizer.py tests/test_data.py input.txt
git commit -m "feat: 项目骨架、tiny Shakespeare 语料、字符级 tokenizer 与 batch 取样"
```

---

### Task 2: stages/01_bigram.py —— 语言模型基线

**Files:**
- Create: `stages/01_bigram.py`

**Interfaces:**
- Consumes: `input.txt`（Task 1）
- Produces: 可执行教学脚本；输出初始 loss = ln(65) 的验证、300 步训练后 loss 下降、采样示例

- [ ] **Step 1: 写脚本**

```python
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

    print(f"训练后 train loss = {mean_loss(model, 'train'):.4f}，"
          f"val loss = {mean_loss(model, 'val'):.4f}")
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
```

- [ ] **Step 2: 运行**

```bash
python stages/01_bigram.py
```

预期：打印初始 loss ≈ 4.174，300 步后 val loss < 3.67，末尾输出一段乱码般的采样文本；断言通过。
若 loss 曲线剧烈震荡（lr 偏大），把 `AdamW(..., lr=0.1)` 改为 `lr=0.05` 后重跑，断言不变。

- [ ] **Step 3: 提交**

```bash
git add stages/01_bigram.py
git commit -m "feat(stages): 01 bigram 基线，用交叉熵下界解释语言模型"
```

---

### Task 3: gpt/config.py + gpt/model.py（LayerNorm 与单头注意力）

**Files:**
- Create: `gpt/config.py`
- Create: `gpt/model.py`（本任务只放 LayerNorm / Head，后续任务追加）
- Create: `tests/test_attention.py`
- Create: `tests/test_model.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `GPTConfig` dataclass，字段：`vocab_size: int = 65`、`block_size: int = 256`、`n_layer: int = 6`、`n_head: int = 6`、`n_embd: int = 384`、`dropout: float = 0.1`、`bias: bool = False`
  - `LayerNorm(dim: int, eps: float = 1e-5)`，参数 `gamma`、`beta`，`forward(x)`
  - `Head(n_embd, head_size, block_size, dropout, bias=False)`，`forward(x, return_attn=False)`；`return_attn=True` 时返回 `(out, att)`，`att` 形状 `[B,T,T]`

- [ ] **Step 1: 写失败的测试**

`tests/test_model.py`：

```python
import torch

from gpt.model import LayerNorm


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    ln = LayerNorm(16)
    ref = torch.nn.LayerNorm(16, eps=1e-5)
    with torch.no_grad():
        ln.gamma.normal_()
        ln.beta.normal_()
        ref.weight.copy_(ln.gamma)
        ref.bias.copy_(ln.beta)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ln(x), ref(x), atol=1e-6)


def test_layernorm_unit_stats():
    torch.manual_seed(0)
    ln = LayerNorm(8)
    x = torch.randn(4, 3, 8)
    y = ln(x)
    assert torch.allclose(y.mean(dim=-1), torch.zeros(4, 3), atol=1e-5)
    assert torch.allclose(y.var(dim=-1, unbiased=False), torch.ones(4, 3), atol=1e-3)
```

`tests/test_attention.py`：

```python
import torch

from gpt.model import Head


def make_head(block_size=16, n_embd=32, head_size=8):
    torch.manual_seed(0)
    return Head(
        n_embd=n_embd,
        head_size=head_size,
        block_size=block_size,
        dropout=0.0,
        bias=False,
    ).eval()


def test_output_shape():
    head = make_head()
    x = torch.randn(2, 10, 32)
    assert head(x).shape == (2, 10, 8)


def test_causality():
    head = make_head()
    x = torch.randn(2, 10, 32)
    x2 = x.clone()
    x2[:, 4:] += 1.0  # 只改未来位置
    out1, out2 = head(x), head(x2)
    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-6)
    assert not torch.allclose(out1[:, 4:], out2[:, 4:], atol=1e-6)


def test_mask_upper_triangle_is_zero():
    head = make_head()
    _, att = head(torch.randn(1, 8, 32), return_attn=True)
    upper = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
    assert att[0][upper].abs().max().item() == 0.0
    assert torch.allclose(att[0].sum(dim=-1), torch.ones(8), atol=1e-5)
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_model.py tests/test_attention.py -v
```

预期：`ModuleNotFoundError: No module named 'gpt.model'`。

- [ ] **Step 3: 实现 config 与 LayerNorm/Head**

`gpt/config.py`：

```python
"""GPT 超参数。默认值即 tiny Shakespeare 的训练配置。"""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
```

`gpt/model.py`：

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_model.py tests/test_attention.py -v
```

预期：5 passed。

- [ ] **Step 5: 提交**

```bash
git add gpt/config.py gpt/model.py tests/test_model.py tests/test_attention.py
git commit -m "feat(model): 手写 LayerNorm 与带因果 mask 的单头注意力"
```

---

### Task 4: gpt/model.py —— 多头注意力、FFN、Block、GPT 主干

**Files:**
- Modify: `gpt/model.py`（在文件末尾追加，不改动已有类）
- Modify: `tests/test_model.py`（追加测试）

**Interfaces:**
- Consumes: `LayerNorm`、`Head`、`GPTConfig`（Task 3）
- Produces:
  - `MultiHeadAttention(config: GPTConfig)`，`forward(x) -> [B,T,C]`
  - `FeedForward(config: GPTConfig)`，`forward(x) -> [B,T,C]`
  - `Block(config: GPTConfig)`，`forward(x) -> [B,T,C]`（pre-LN + 残差）
  - `GPT(config: GPTConfig)`，`forward(idx, targets=None) -> (logits[B,T,V], loss|None)`；`lm_head.weight` 与 `tok_emb.weight` 共享

- [ ] **Step 1: 写失败的测试**

在 `tests/test_model.py` 末尾追加：

```python
from gpt.config import GPTConfig
from gpt.model import GPT


def small_config(**kwargs):
    base = dict(
        vocab_size=65,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    base.update(kwargs)
    return GPTConfig(**base)


def test_gpt_forward_shape():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.randint(0, 65, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, 65)
    assert loss.dim() == 0


def test_weight_tying_saves_params():
    model = GPT(GPTConfig())
    assert model.lm_head.weight is model.tok_emb.weight


def test_parameter_count():
    model = GPT(GPTConfig())
    n = sum(p.numel() for p in model.parameters())
    assert 10_000_000 <= n <= 11_000_000, n
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_model.py -v
```

预期：`AttributeError: module 'gpt.model' has no attribute 'GPT'`。

- [ ] **Step 3: 实现 MultiHeadAttention / FeedForward / Block / GPT**

在 `gpt/model.py` 末尾追加：

```python
class MultiHeadAttention(nn.Module):
    """n_head 个独立的 Head 并行计算，拼接后过一个输出投影。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList(
            [
                Head(
                    config.n_embd,
                    head_size,
                    config.block_size,
                    config.dropout,
                    config.bias,
                )
                for _ in range(config.n_head)
            ]
        )
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # [B,T,C]
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """逐 token 的两层 MLP：C → 4C → C。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """pre-LN 结构：x = x + Attn(LN(x))；x = x + FFN(LN(x))。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln2 = LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList(
            [Block(config) for _ in range(config.n_layer)]
        )
        self.ln_f = LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # 权重共享
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("ffn.net.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)  # [B,T,C]
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B,T,V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_model.py -v
```

预期：6 passed（含 Task 3 的 2 个）。

- [ ] **Step 5: 提交**

```bash
git add gpt/model.py tests/test_model.py
git commit -m "feat(model): 多头注意力、FFN、pre-LN Block 与 GPT 主干"
```

---

### Task 5: GPT.generate 与 configure_optimizers

**Files:**
- Modify: `gpt/model.py`（在 `GPT` 类内追加两个方法）
- Modify: `tests/test_model.py`（追加测试）

**Interfaces:**
- Consumes: Task 4 的 `GPT`
- Produces:
  - `GPT.generate(idx: Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None) -> Tensor`，生成后序列长度 = 原长度 + max_new_tokens
  - `GPT.configure_optimizers(weight_decay: float, lr: float, betas: tuple[float, float]) -> torch.optim.AdamW`，两个参数组：`dim>=2` 带 weight_decay，其余 0

- [ ] **Step 1: 写失败的测试**

在 `tests/test_model.py` 末尾追加：

```python
def test_generate_length():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.zeros(1, 5, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=7, temperature=1.0)
    assert out.shape == (1, 12)


def test_generate_beyond_block_size():
    torch.manual_seed(0)
    model = GPT(small_config(block_size=8))
    idx = torch.zeros(1, 10, dtype=torch.long)  # 提示长度已超过 block_size
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 15)


def test_generate_top_k_respected():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.zeros(1, 3, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=20, temperature=1.0, top_k=1)
    assert out.shape == (1, 23)


def test_optimizer_groups():
    model = GPT(GPTConfig())
    opt = model.configure_optimizers(weight_decay=0.1, lr=3e-4, betas=(0.9, 0.95))
    assert len(opt.param_groups) == 2
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_model.py -v
```

预期：`AttributeError: 'GPT' object has no attribute 'generate'`。

- [ ] **Step 3: 实现两个方法**

在 `gpt/model.py` 的 `GPT` 类内、`forward` 之后追加：

```python
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # 只关心最后一个位置
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                top_values, _ = torch.topk(logits, k)
                logits[logits < top_values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    def configure_optimizers(
        self, weight_decay: float, lr: float, betas: tuple[float, float]
    ) -> torch.optim.AdamW:
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_model.py tests/test_attention.py -v
```

预期：10 passed。

- [ ] **Step 5: 提交**

```bash
git add gpt/model.py tests/test_model.py
git commit -m "feat(model): 采样生成与 AdamW 参数分组"
```

---

### Task 6: stages 02–04 —— 注意力、多头、Block 教学脚本 + 交叉验证

**Files:**
- Create: `stages/02_attention.py`
- Create: `stages/03_multihead.py`
- Create: `stages/04_block.py`
- Create: `tests/test_stages.py`

**Interfaces:**
- Consumes: `gpt/model.py`（仅测试里用）
- Produces:
  - `stages/02_attention.py`：`causal_attention(q, k, v) -> (out, att)`
  - `stages/04_block.py`：`LayerNorm` 类（手写，与 `gpt.model.LayerNorm` 同语义）
  - `tests/test_stages.py`：`load_stage(filename)` 帮助函数，按路径加载数字开头脚本

- [ ] **Step 1: 写失败测试**

`tests/test_stages.py`：

```python
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_stage(filename: str):
    path = ROOT / "stages" / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage02_attention_matches_head():
    torch.manual_seed(0)
    stage2 = load_stage("02_attention.py")
    from gpt.model import Head

    head = Head(n_embd=32, head_size=8, block_size=16, dropout=0.0, bias=False).eval()
    x = torch.randn(2, 10, 32)
    out = head(x)
    q, k, v = head.query(x), head.key(x), head.value(x)
    ref, att = stage2.causal_attention(q, k, v)
    assert torch.allclose(out, ref, atol=1e-6)
    assert att.shape == (2, 10, 10)


def test_stage04_layernorm_matches_torch():
    torch.manual_seed(0)
    stage4 = load_stage("04_block.py")
    ln = stage4.LayerNorm(16)
    ref = torch.nn.LayerNorm(16, eps=1e-5)
    with torch.no_grad():
        ln.gamma.normal_()
        ln.beta.normal_()
        ref.weight.copy_(ln.gamma)
        ref.bias.copy_(ln.beta)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ln(x), ref(x), atol=1e-6)
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_stages.py -v
```

预期：`FileNotFoundError`（stages 目录还没有脚本）。

- [ ] **Step 3: 写 stages/02_attention.py**

```python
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
    att = F.softmax(att, dim=-1)                 # 每行归一化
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
    v2[:, 4:] += 100.0                      # 只改未来位置的 value
    out2, _ = causal_attention(q, k, v2)
    assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-5), "过去输出不受未来影响"
    print("因果性验证通过：修改未来 token 不改变过去位置的输出。")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 写 stages/03_multihead.py**

```python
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
    out, att = causal_attention(q, k, v)                        # [B,n_head,T,hs]
    out = out.transpose(1, 2).contiguous().view(B, T, C)        # 拼接各头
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
```

- [ ] **Step 5: 写 stages/04_block.py**

```python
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
        x = x + self.attn(self.ln1(x))   # 残差 1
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
    print("LN 统计量：", LayerNorm(C)(x)[0, 0].mean().item(),
          LayerNorm(C)(x)[0, 0].var(unbiased=False).item())

    block = Block(C)
    out = block(x)
    out.sum().backward()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"{name} 没有梯度"
    print("残差直通与梯度回传验证通过。")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 运行测试与三个脚本**

```bash
python -m pytest tests/test_stages.py -v
python stages/02_attention.py
python stages/03_multihead.py
python stages/04_block.py
```

预期：2 passed；三个脚本各自打印并断言通过。

- [ ] **Step 7: 提交**

```bash
git add stages/02_attention.py stages/03_multihead.py stages/04_block.py tests/test_stages.py
git commit -m "feat(stages): 02 注意力 / 03 多头 / 04 Block 教学脚本与交叉验证"
```

---

### Task 7: stages/05_gpt.py —— 组装演示

**Files:**
- Create: `stages/05_gpt.py`

**Interfaces:**
- Consumes: 无（自包含，与 gpt/model.py 结构一致但简化）
- Produces: 可执行脚本，打印张量形状并验证生成可解码

- [ ] **Step 1: 写脚本**

```python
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
```

- [ ] **Step 2: 运行**

```bash
python stages/05_gpt.py
```

预期：依次打印 `输入 ids: (2, 8)`、`tok+pos 嵌入: (2, 8, 16)`、两次 Block 输出、`logits: (2, 8, 65)`、未训练模型的 loss 数值（约 4–5）、10 个生成 id；断言通过。

- [ ] **Step 3: 提交**

```bash
git add stages/05_gpt.py
git commit -m "feat(stages): 05 组装 MiniGPT，打印全链路张量形状"
```

---

### Task 8: gpt/train.py —— 训练脚本

**Files:**
- Create: `gpt/train.py`
- Create: `tests/test_training.py`

**Interfaces:**
- Consumes: `CharTokenizer`、`GPTConfig`、`GPT`、`read_text`/`split_text`/`get_batch`
- Produces:
  - `get_lr(step, base_lr, warmup, max_steps) -> float`
  - `train(args) -> dict`：`args` 需含 `steps, batch_size, block_size, n_layer, n_head, n_embd, dropout, lr, warmup, weight_decay, eval_interval, eval_iters, device, seed, data, out, log, plot`；返回 `{"final": {...}, "ckpt": str}`
  - checkpoint 结构：`{"model": state_dict, "config": dataclass-as-dict, "chars": list[str]}`
  - `tests/test_training.py` 里的小样本过拟合测试与训练 smoke 测试

- [ ] **Step 1: 写失败测试**

`tests/test_training.py`：

```python
import time

import torch

from gpt.config import GPTConfig
from gpt.data import get_batch
from gpt.model import GPT


def test_overfit_one_batch():
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=65, block_size=16, n_layer=2, n_head=2, n_embd=64, dropout=0.0
    )
    model = GPT(cfg)
    data = torch.randint(0, 65, (4096,), dtype=torch.long)
    x, y = get_batch(data, block_size=16, batch_size=4)
    opt = model.configure_optimizers(weight_decay=0.0, lr=3e-3, betas=(0.9, 0.99))
    start = time.time()
    loss = None
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.time() - start
    assert elapsed < 90, f"CPU 过拟合测试太慢：{elapsed:.1f}s"
    assert loss.item() < 0.5, f"300 步应记住这 64 个 token：loss={loss.item():.4f}"


def test_train_smoke(tmp_path):
    from gpt.train import train

    class Args:
        steps = 6
        batch_size = 4
        block_size = 32
        n_layer = 2
        n_head = 2
        n_embd = 64
        dropout = 0.0
        lr = 1e-3
        warmup = 2
        weight_decay = 0.0
        eval_interval = 3
        eval_iters = 2
        device = "cpu"
        seed = 0
        data = "input.txt"
        out = str(tmp_path / "model.pt")
        log = str(tmp_path / "train_log.json")
        plot = str(tmp_path / "loss.png")

    result = train(Args())
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "train_log.json").exists()
    ckpt = torch.load(tmp_path / "model.pt", map_location="cpu")
    assert set(ckpt) == {"model", "config", "chars"}
    assert ckpt["config"]["n_layer"] == 2
    assert "val" in result["final"]
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_training.py -v
```

预期：`ModuleNotFoundError: No module named 'gpt.train'`。

- [ ] **Step 3: 实现 train.py**

`gpt/train.py`：

```python
"""训练 GPT：warmup + cosine 学习率、周期 eval、保存 checkpoint、画 loss 曲线。

用法：
    python -m gpt.train                      # 默认 3000 步，约 10–15 分钟
    python -m gpt.train --steps 200          # 快速冒烟
"""
import argparse
import contextlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from gpt.config import GPTConfig
from gpt.data import get_batch, read_text, split_text
from gpt.model import GPT
from gpt.tokenizer import CharTokenizer


def get_lr(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device):
    model.eval()
    out = {}
    for split, d in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(args.eval_iters)
        for i in range(args.eval_iters):
            x, y = get_batch(d, args.block_size, args.batch_size, device)
            with make_autocast(device):
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def plot_loss(log: list[dict], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [r["train"] for r in log], label="train")
    ax.plot(steps, [r["val"] for r in log], label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(args) -> dict:
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    text = read_text(Path(args.data))
    tokenizer = CharTokenizer(text)
    train_text, val_text = split_text(text)
    train_data = torch.tensor(
        tokenizer.encode(train_text), dtype=torch.long, device=device
    )
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long, device=device)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_params / 1e6:.2f}M | 设备 {device} | 语料 {len(text)} 字符")

    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay, lr=args.lr, betas=(0.9, 0.95)
    )
    log, start = [], time.time()
    for step in range(args.steps):
        lr = get_lr(step, args.lr, args.warmup, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        with make_autocast(device):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps - 1:
            stats = estimate_loss(model, train_data, val_data, args, device)
            log.append(
                {"step": step, "train": stats["train"], "val": stats["val"], "lr": lr}
            )
            print(
                f"step {step:4d} | train {stats['train']:.4f} | "
                f"val {stats['val']:.4f} | lr {lr:.2e} | {time.time() - start:6.1f}s"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": asdict(config), "chars": tokenizer.chars},
        args.out,
    )
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text(json.dumps(log, indent=2), encoding="utf-8")
    if args.plot:
        plot_loss(log, args.plot)
    return {"final": log[-1], "ckpt": args.out}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="训练 tiny Shakespeare GPT")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--data", type=str, default="input.txt")
    p.add_argument("--out", type=str, default="ckpt/model.pt")
    p.add_argument("--log", type=str, default="docs/train_log.json")
    p.add_argument("--plot", type=str, default="docs/loss.png")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_training.py -v
```

预期：2 passed（过拟合测试约 2–10 秒）。

- [ ] **Step 5: 提交**

```bash
git add gpt/train.py tests/test_training.py
git commit -m "feat(train): warmup+cosine 训练循环、周期 eval、checkpoint 与 loss 曲线"
```

---

### Task 9: gpt/sample.py —— 生成脚本

**Files:**
- Create: `gpt/sample.py`
- Modify: `tests/test_training.py`（追加 sampling 测试）

**Interfaces:**
- Consumes: checkpoint（Task 8 产物）
- Produces:
  - `load_model(ckpt_path, device="cpu") -> (GPT, CharTokenizer)`
  - `generate_text(model, tokenizer, prompt="", max_new_tokens=400, temperature=0.8, top_k=50, device="cpu", seed=None) -> str`

- [ ] **Step 1: 写失败测试**

在 `tests/test_training.py` 末尾追加：

```python
def test_generate_text_from_checkpoint(tmp_path):
    from gpt.sample import generate_text, load_model
    from gpt.train import train

    class Args:
        steps = 3
        batch_size = 4
        block_size = 16
        n_layer = 2
        n_head = 2
        n_embd = 32
        dropout = 0.0
        lr = 1e-3
        warmup = 1
        weight_decay = 0.0
        eval_interval = 2
        eval_iters = 1
        device = "cpu"
        seed = 0
        data = "input.txt"
        out = str(tmp_path / "m.pt")
        log = str(tmp_path / "l.json")
        plot = str(tmp_path / "p.png")

    train(Args())
    model, tokenizer = load_model(tmp_path / "m.pt")
    text = generate_text(
        model, tokenizer, prompt="ROMEO:", max_new_tokens=20, temperature=1.0, seed=0
    )
    assert text.startswith("ROMEO:")
    assert len(text) == len("ROMEO:") + 20
    assert all(c in tokenizer.stoi for c in text)
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_training.py::test_generate_text_from_checkpoint -v
```

预期：`ModuleNotFoundError: No module named 'gpt.sample'`。

- [ ] **Step 3: 实现 sample.py**

```python
"""从 checkpoint 生成文本。

用法：
    python -m gpt.sample --prompt "ROMEO:" --max_new_tokens 500
"""
import argparse
from pathlib import Path

import torch

from gpt.config import GPTConfig
from gpt.model import GPT
from gpt.tokenizer import CharTokenizer


def load_model(ckpt_path, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = CharTokenizer("".join(ckpt["chars"]))
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str = "",
    max_new_tokens: int = 400,
    temperature: float = 0.8,
    top_k: int | None = 50,
    device: str = "cpu",
    seed: int | None = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.stoi["\n"]]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(out[0].tolist())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从 checkpoint 生成文本")
    p.add_argument("--ckpt", type=str, default="ckpt/model.pt")
    p.add_argument("--prompt", type=str, default="ROMEO:")
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--num_samples", type=int, default=2)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", type=str, default="docs/samples.txt")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    model, tokenizer = load_model(args.ckpt, args.device)
    chunks = []
    for i in range(args.num_samples):
        text = generate_text(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
            seed=args.seed + i,
        )
        chunks.append(f"--- sample {i + 1} (T={args.temperature}, top_k={args.top_k}) ---\n{text}\n")
        print(chunks[-1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write("\n".join(chunks))
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_training.py -v
```

预期：3 passed。

- [ ] **Step 5: 提交**

```bash
git add gpt/sample.py tests/test_training.py
git commit -m "feat(sample): 从 checkpoint 加载并采样生成文本"
```

---

### Task 10: 正式训练与生成（产出真实证据）

**Files:**
- Create: `ckpt/model.pt`（gitignore 忽略，不入库）
- Create: `docs/train_log.json`
- Create: `docs/loss.png`
- Create: `docs/samples.txt`

**Interfaces:**
- Consumes: `gpt.train`、`gpt.sample`
- Produces: 满足验收标准的 checkpoint、loss 曲线、样本文本

- [ ] **Step 1: 启动正式训练（后台任务）**

在 `gpt-from-scratch/` 下：

```bash
python -m gpt.train
```

- [ ] **Step 2: 监控并确认完成**

等待约 10–15 分钟，观察日志最后几行。预期：`val loss ≤ 1.6`。
若 3000 步后 val loss 仍 > 1.6，追加运行：

```bash
python -m gpt.train --steps 6000 --out ckpt/model.pt --plot docs/loss.png
```

- [ ] **Step 3: 生成文本并保存】

```bash
python -m gpt.sample --ckpt ckpt/model.pt --prompt "ROMEO:" --max_new_tokens 500 --num_samples 2
```

预期：`docs/samples.txt` 中出现成对白格式、拼写近似英文的莎剧风格文本；`ROMEO:` 后能接出对话。

- [ ] **Step 4: 核对证据文件**

```bash
python -c "import json; d=json.load(open('docs/train_log.json')); print('final val =', d[-1]['val'])"
```

预期打印 final val ≤ 1.6。

- [ ] **Step 5: 提交**

```bash
git add docs/train_log.json docs/loss.png docs/samples.txt
git commit -m "feat: 正式训练结果——loss 曲线、训练日志与生成样例"
```

---

### Task 11: 文档与总览图

**Files:**
- Create: `README.md`
- Create: `docs/00-总览-数据流.md`
- Create: `docs/01-bigram与交叉熵.md`
- Create: `docs/02-注意力机制.md`
- Create: `docs/03-多头注意力.md`
- Create: `docs/04-残差-LayerNorm-FFN-位置编码.md`
- Create: `docs/05-GPT组装与生成.md`
- Create: `docs/06-调参与常见坑.md`
- Create: `scripts/draw_dataflow.py` + 运行它生成 `docs/dataflow.png`

**Interfaces:**
- Consumes: 所有已实现代码与 Task 10 的真实结果
- Produces: 可自学的文档集

每篇文档的**必须包含**（缺一不可）：

- `README.md`：项目一句话介绍；环境要求（Python 3.12 / torch 2.5.1 / GPU）；运行顺序（stages 01→05、`pytest`、`python -m gpt.train`、`python -m gpt.sample`）；目录结构；验收结果（实际 val loss 数值贴出）。
- `00-总览-数据流.md`：ASCII 数据流图（训练与生成两条链路各一）；`docs/dataflow.png` 引用；`[B,T]`、`[B,T,C]`、`[B,T,V]` 三种形状的说明；loss 从哪里来、梯度往哪里去。
- `01-bigram与交叉熵.md`：为什么初始 loss = ln(65)；交叉熵公式；bigram 的局限（只看一个字符）。
- `02-注意力机制.md`：Q/K/V 的直觉（查询、键、值）；为什么除以 √d；因果 mask 的必要性；用 `stages/02_attention.py` 的 6×6 矩阵截图/贴出数值说明。
- `03-多头注意力.md`：为什么要多头；`view(B,T,n_head,hs).transpose(1,2)` 的维度变化逐行解释；拼接与投影的作用。
- `04-残差-LayerNorm-FFN-位置编码.md`：pre-LN vs post-LN；为什么残差能缓解梯度消失；LayerNorm 公式；learned 位置编码 vs RoPE 的原理与取舍（不实现）；FFN 为什么是 4C。
- `05-GPT组装与生成.md`：完整链路；采样参数 temperature/top_k 的直观解释（举两个极端值说明）；权重共享的动机；从 `docs/samples.txt` 里贴一段真实生成。
- `06-调参与常见坑.md`：至少 8 条真实坑：bf16 autocast、学习率过大导致 loss 爆炸、忘记 `model.eval()` 导致 eval 波动、mask 形状、位置编码越界、权重共享与 state_dict、checkpoint 恢复、显存/速度优化建议。

`scripts/draw_dataflow.py`（运行后生成 `docs/dataflow.png`）：

```python
"""生成训练数据流示意图 docs/dataflow.png（英文标签，避免中文字体缺失）。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

STEPS = [
    "text -> ids",
    "tok+pos\nembeddings",
    "x N Block\n(pre-LN)",
    "final LN",
    "lm_head\nlogits",
    "cross-entropy\nloss",
]

fig, ax = plt.subplots(figsize=(12, 2.2))
ax.axis("off")
for i, label in enumerate(STEPS):
    x = i * 2
    box = FancyBboxPatch(
        (x, 0.25), 1.5, 0.6, boxstyle="round,pad=0.05",
        facecolor="#eef4ff", edgecolor="#4a6fa5",
    )
    ax.add_patch(box)
    ax.text(x + 0.75, 0.55, label, ha="center", va="center", fontsize=8)
    if i < len(STEPS) - 1:
        ax.annotate(
            "", xy=(x + 1.95, 0.55), xytext=(x + 1.5, 0.55),
            arrowprops=dict(arrowstyle="->", color="#4a6fa5"),
        )
ax.set_xlim(-0.2, 11.8)
ax.set_ylim(0.1, 1.0)
fig.tight_layout()
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/dataflow.png", dpi=140)
print("saved docs/dataflow.png")
```

- [ ] **Step 1: 写 README.md 与 00–06 六篇文档**（按上面「必须包含」逐条覆盖）
- [ ] **Step 2: 写 scripts/draw_dataflow.py 并运行**

```bash
python scripts/draw_dataflow.py
```

预期：`docs/dataflow.png` 生成，用图片查看器打开确认框与箭头清晰。

- [ ] **Step 3: 提交**

```bash
git add README.md docs/00-总览-数据流.md docs/01-bigram与交叉熵.md docs/02-注意力机制.md docs/03-多头注意力.md docs/04-残差-LayerNorm-FFN-位置编码.md docs/05-GPT组装与生成.md docs/06-调参与常见坑.md docs/dataflow.png scripts/draw_dataflow.py
git commit -m "docs: 中文讲解、数据流总览图与调参避坑清单"
```

---

### Task 12: 最终验证

**Files:**
- Modify: `README.md`（补验收清单勾选与实测数值）

- [ ] **Step 1: 全量测试**

```bash
python -m pytest -q
```

预期：全部通过，少于 3 分钟。

- [ ] **Step 2: 五个教学脚本逐个跑通**

```bash
python stages/01_bigram.py; python stages/02_attention.py; python stages/03_multihead.py; python stages/04_block.py; python stages/05_gpt.py
```

预期：五个脚本断言全部通过。

- [ ] **Step 3: 复核验收证据**

```bash
python -c "import json; d=json.load(open('docs/train_log.json')); print('final val =', d[-1]['val'])"
python -c "print(open('docs/samples.txt', encoding='utf-8').read()[:600])"
```

预期：val ≤ 1.6，样例文本为莎剧风格。

- [ ] **Step 4: 按 spec 第 8 节逐项勾选 README 验收清单，提交**

```bash
git add README.md
git commit -m "docs: 完成验收清单与实测结果"
```

---

## Self-Review

- **Spec 覆盖**：Task 1↔spec 6.2/6.3；Task 3/4/5↔6.1/6.4；Task 6/7↔6.7；Task 8↔6.5；Task 9↔6.6；Task 10↔M3；Task 11↔M4；Task 12↔spec 第 8 节验收清单。spec 里 `01_bigram.py` 的断言（初始 loss=ln65）在 Task 2，`stages 02–05` 在 Task 6/7。
- **占位符扫描**：无 TBD/TODO；每个代码文件都给了完整内容；文档任务用「必须包含」清单约束，无「自行补充」。
- **类型一致性**：`get_batch(data, block_size, batch_size, device)` 在 data.py、train.py、tests 中签名一致；`GPTConfig` 字段名在各处一致；`causal_attention(q,k,v) -> (out, att)` 在 02、03、test_stages 中一致；`load_model` 返回 `(GPT, CharTokenizer)` 与 test 使用一致；checkpoint 键 `model/config/chars` 在 train 保存与 sample 加载中一致。
