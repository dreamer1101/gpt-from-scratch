# 从零实现 GPT（tiny Shakespeare）设计文档

日期：2026-12-13
状态：待实现
项目根目录：`gpt-from-scratch/`（本仓库）

## 1. 背景与目标

目标：从零手写一个 GPT（decoder-only Transformer）语言模型，在 tiny Shakespeare
字符级语料上完成训练与生成，用于**吃透原理**——每个部件都能讲清楚、能单独验证。

成功标准：

1. `stages/01–05` 五个教学脚本全部可独立运行，且内部断言通过。
2. `gpt/` 正式实现能在本机 RTX 3080（10GB）上完成训练：val loss ≤ 1.6
   （初始 loss 约 4.17 = ln 65），单次训练 < 20 分钟。
3. `sample.py` 能加载 checkpoint 并生成莎士比亚风格文本（含 `ROMEO:` 式换行对白）。
4. `pytest` 全绿，含因果性测试（未来 token 不影响过去位置输出）。
5. 中文文档：数据流总览、每阶段讲解、调参与常见坑、实际训练曲线与样例。

## 2. 非目标（明确不做）

- 不做 API 服务、Web 界面、聊天应用。
- 不追求 SOTA 生成质量，不训练大模型、不做分布式。
- 不实现 RoPE / GQA / MoE / FlashAttention；文档中仅对比说明 RoPE 原理。
- 不用 HuggingFace `transformers`、`nn.MultiheadAttention`、`nn.Transformer*`。

## 3. 环境

- Windows，RTX 3080 10GB，Python 3.12.8，PyTorch 2.5.1+cu121（CUDA 可用）。
- 已安装 matplotlib 3.11.2、pytest 9.2.0。
- 允许依赖：`torch`、`numpy`、`matplotlib`、`pytest`。除此之外只用标准库。
- 实现约束：核心层只允许用 `nn.Linear`、`nn.Embedding`、`nn.Dropout`、`nn.Module`、
  `F.softmax` 等基础算子；LayerNorm、self-attention、多头切分、因果 mask、
  FFN、位置编码、损失与训练循环全部手写。

## 4. 目录结构

```
gpt-from-scratch/
├── gpt/
│   ├── __init__.py
│   ├── config.py        # GPTConfig dataclass
│   ├── tokenizer.py     # CharTokenizer
│   ├── data.py          # 下载/读取语料，划分，get_batch
│   ├── model.py         # LayerNorm/Head/MultiHeadAttention/FeedForward/Block/GPT
│   ├── train.py         # 训练循环、eval、保存 ckpt、记录 loss
│   └── sample.py        # 加载 ckpt 生成文本
├── stages/
│   ├── 01_bigram.py     # bigram 语言模型 + 交叉熵
│   ├── 02_attention.py  # 单头 self-attention（含因果 mask）
│   ├── 03_multihead.py  # 多头切分/拼接/输出投影
│   ├── 04_block.py      # 手写 LayerNorm + 残差 + FFN + 位置编码
│   └── 05_gpt.py        # 组装完整模型，打印各张量形状
├── tests/
│   ├── test_tokenizer.py
│   ├── test_attention.py
│   ├── test_model.py
│   ├── test_stages.py
│   └── test_training.py
├── docs/
│   ├── 00-总览-数据流.md
│   ├── 01-bigram与交叉熵.md
│   ├── 02-注意力机制.md
│   ├── 03-多头注意力.md
│   ├── 04-残差-LayerNorm-FFN-位置编码.md
│   ├── 05-GPT组装与生成.md
│   ├── 06-调参与常见坑.md
│   ├── loss.png         # 实际训练曲线（交付时生成）
│   └── samples.txt      # 实际生成样例（交付时生成）
├── input.txt            # tiny Shakespeare 语料（约 1.1MB，char 级，vocab 65）
├── .gitignore           # __pycache__/、*.pyc、ckpt/、.pytest_cache/
└── README.md
```

## 5. 数据流

训练一步：

```
input.txt ──CharTokenizer──> ids (int64 [T])
  └─ get_batch(ids) ──> x[B,T], y[B,T]（y 为 x 右移一位）
       └─> tok_emb(x)[B,T,C] + pos_emb[0:T]
            └─> N × Block（pre-LN：x = x + Attn(LN(x))；x = x + FFN(LN(x))）
                 └─> final LN ──> lm_head ──> logits[B,T,65]
                      └─> cross_entropy(logits.view(-1,65), y.view(-1)) ──> loss
                           └─> backward ──> grad clip 1.0 ──> AdamW.step()
```

生成一步：

```
prompt ──encode──> ids[1,T]
  loop max_new_tokens:
    logits = GPT(ids[:, -block_size:])[:, -1, :] / temperature
    top-k 截断 ──> softmax ──> multinomial 采样 ──> append
```

## 6. 模块设计

### 6.1 `gpt/config.py`

```python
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

参数规模约 10.7M（含 tied embedding），两个文件合计约 43MB fp32。

### 6.2 `gpt/tokenizer.py`

- `CharTokenizer(text)`：`chars = sorted(set(text))`，`stoi`/`itos` 两个 dict。
- `encode(str) -> list[int]`；`decode(list[int]) -> str`；`vocab_size` 属性。
- 单独提供 `load(path)`，语料文件固定为 `input.txt`。

### 6.3 `gpt/data.py`

- `download_if_missing(path="input.txt")`：从
  `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
  下载；失败抛出带说明的异常（提示手动放置文件）。不静默联网重试。
- `split(text, val_ratio=0.1)`：前 90% 训练、后 10% 验证，返回 `(train_text, val_text)`。
- 编码后整体 `torch.tensor(..., dtype=torch.long)`，语料仅约 1.1M 字符，直接驻留 GPU。
- `get_batch(data: Tensor, block_size, batch_size, device) -> (x, y)`：
  随机起点 `i in [0, len(data)-block_size-1)`，`x = data[i:i+block_size]`，
  `y = data[i+1:i+1+block_size]`，两者形状 `[B, T]`。

### 6.4 `gpt/model.py`

手写组件（全部继承 `nn.Module`）：

1. `LayerNorm(n_embd, eps=1e-5)`：手算均值/方差/归一化，含可学习 `gamma` 与 `beta`；
   `config.bias` 只控制各 `Linear` 是否带 bias，不影响 LayerNorm。
2. `Head`：单头 attention。`key/query/value` 各一个 `Linear(C, head_size, bias=False)`；
   `scale = head_size ** -0.5`；`att = (q @ k.transpose(-2,-1)) * scale`；
   `att = att.masked_fill(tril == 0, -inf)`；`att = F.softmax(att, dim=-1)`；
   `out = dropout(att) @ v`；可选 `return_attn=True` 返回注意力权重供测试使用。
3. `MultiHeadAttention`：`head_size = C // n_head`，`n_head` 个 `Head`，输出拼接后过
   `proj = Linear(C, C, bias=False)`。
4. `FeedForward`：`Linear(C, 4C)` → GELU → `Linear(4C, C)`。
5. `Block`：pre-LN，`x = x + attn(ln1(x))`，`x = x + ffn(ln2(x))`。
6. `GPT`：`tok_emb`、`pos_emb`（learned `nn.Embedding(block_size, n_embd)`）、
   `blocks`、`ln_f`、`lm_head = Linear(n_embd, vocab_size, bias=False)`；**权重共享**
   `lm_head.weight = tok_emb.weight`（nanoGPT 做法，参数更少且效果通常更好）。
   - `forward(idx, targets=None, return_attn=False) -> (logits, loss)`；目标为空时 loss 为 None。
   - `generate(idx, max_new_tokens, temperature=1.0, top_k=None) -> idx`，
     每次只保留最后 `block_size` 个 token；`@torch.no_grad()`。
   - `configure_optimizers(weight_decay, lr, betas)`：按 nanoGPT 分组——`p.dim() >= 2`
     的参数（所有 Linear 权重、embedding、lm_head 共享权重）加 weight decay；`p.dim() < 2`
     的参数（LayerNorm 的 gamma/beta）不加。
   - 初始化：`N(0, 0.02)`；`Block` 中残差投影（`proj`、`ffn` 第二个 Linear）按
     `1/sqrt(2 * n_layer)` 缩放。

### 6.5 `gpt/train.py`

命令行入口，默认值即上表配置：

- 参数：`--steps 3000`、`--batch_size 64`、`--lr 3e-4`、`--warmup 200`、
  `--eval_interval 250`、`--eval_iters 50`、`--device auto`、`--seed 1337`、
  `--out ckpt/model.pt`、`--log docs/train_log.json`、`--plot docs/loss.png`。
- 学习率：线性 warmup 200 步 → cosine 衰减到 `lr/10`。
- 训练循环：AdamW(betas=(0.9, 0.95))，grad clip 1.0，bf16 autocast（不支持则 fp32）。
- 每 `eval_interval` 步：在 train/val 各抽 `eval_iters` 个 batch 估算平均 loss（不反传），
  记录到 `train_log.json`，并打印 `step / train / val / lr / 耗时`。
- 结束：保存 `{"model": state_dict, "config": asdict(config), "tokenizer_chars": chars}`；
  用 matplotlib 画 train/val loss 曲线到 `docs/loss.png`。
- 可复现：`torch.manual_seed(seed)`；cudnn 默认设置，不强制确定性以保留速度。

### 6.6 `gpt/sample.py`

- 参数：`--ckpt`、`--prompt`、`--max_new_tokens 400`、`--temperature 0.8`、`--top_k 50`、
  `--num_samples 2`、`--seed`。
- 从 checkpoint 恢复模型并 `eval()`；打印生成文本，同时追加写入 `docs/samples.txt`。

### 6.7 `stages/` 教学脚本

每个脚本 ≤120 行、自包含、带 `assert` 演示，提供可导入的函数（供测试交叉验证），
用 `if __name__ == "__main__": main()` 保护：

- `01_bigram.py`：`BigramLM`（embedding(lookup) 表，直接对下一字符做分类）。
  演示：初始 loss ≈ ln(65) = 4.174；训练 300 步后 loss 明显下降；生成几个字符对照。
- `02_attention.py`：`self_attention(q, k, v, head_size)` 手写单头 + 因果 mask，
  打印 `T×T` 注意力矩阵示例，断言：上三角为 0、位置 t 的输出只依赖 ≤t 的输入。
- `03_multihead.py`：`multi_head(x, Wq, Wk, Wv, Wproj, n_head)`，打印切分后每个 head
  的形状，断言拼接前后形状一致、各 head 子空间独立。
- `04_block.py`：手写 `layer_norm(x, g, b)`、`ffn`、带残差的 `block`，
  断言 LN 输出均值≈0、方差≈1；残差梯度不消失（打印梯度范数）。
- `05_gpt.py`：自包含实现一个 2 层小 GPT（不 import 前几个 stage，避免数字文件名导入的
  麻烦），输入随机 token，打印每步张量形状，断言输出形状 `[B,T,65]`、生成 10 个 token
  可解码。

### 6.8 测试（pytest）

- `test_tokenizer.py`：encode/decode 往返；vocab 65；未知字符报错。
- `test_attention.py`：
  - 输出形状 `[B,T,C]`；
  - **因果性**：固定权重，输入仅在位置 ≥4 处不同，断言位置 <4 的输出一致（1e-6）；
  - mask：`return_attn=True` 时上三角权重恰为 0；
  - 多头拼接后形状 `[B,T,C]`。
- `test_model.py`：GPT 前向形状；参数规模在 10–11M 区间；初始 loss 与 ln(65) 相差 < 0.25
  （实测约 4.2–4.3）；generate 只前进 max_new_tokens 且不超过 block_size 上下文；
  optimizer 分组：decay 与 no-decay 的参数集合都非空。
- `test_stages.py`：用 `importlib.util.spec_from_file_location` 按文件路径加载
  `stages/02_attention.py` 的 `self_attention`，与 `gpt/model.py` 的 `Head` 在复制同一组
  权重后输出一致（1e-6）；`stages/04_block.py` 的 `layer_norm` 与
  `nn.LayerNorm` 在复制 gamma/beta 后数值一致。
- `test_training.py`：小样本过拟合测试——用小配置（2 层 / 2 头 / 64 维 / block 64）
  在 CPU 上取 1 个 batch 训练 200 步，loss < 0.5，耗时 < 90 秒
  （标记 `@pytest.mark.slow`，默认仍执行）。
- 测试统一设置 `torch.manual_seed`，dropout 置 0 / 模型 `eval()` 以消除随机性。

## 7. 里程碑

| 阶段 | 产出 | 验收 |
|---|---|---|
| M0 | 仓库骨架、`.gitignore`、数据下载、`01_bigram.py` | `python stages/01_bigram.py` 跑通并打印 loss 曲线数值 |
| M1 | `stages/02–05` 教学脚本 | 四个脚本各自断言通过，能说出每一步形状 |
| M2 | `gpt/` 完整实现 + 全部 pytest | `pytest -q` 全绿 |
| M3 | 真实训练 + 生成 + 曲线 | val loss ≤ 1.6，`docs/samples.txt` 有像样莎剧文本 |
| M4 | 中文文档与总览图 | 六篇文档齐全，数据流图清晰 |

每个里程碑独立 commit。

## 8. 验收清单（最终交付）

- [ ] `python -m stages.01_bigram` … `05_gpt` 全部可运行且断言通过
- [ ] `pytest -q` 全绿
- [ ] `python -m gpt.train` 在 3080 上 < 20 分钟完成，val loss ≤ 1.6
- [ ] `python -m gpt.sample` 生成文本像莎士比亚风格，样例写入 `docs/samples.txt`
- [ ] `docs/loss.png` 为**实际训练**曲线
- [ ] `README.md` 含环境、运行顺序、目录说明
- [ ] 六个中文讲解文档齐全

## 9. 风险与应对

| 风险 | 应对 |
|---|---|
| 下载语料失败 | `data.py` 抛出明确错误并提示手动放置 `input.txt`；交付前先联网下载并入库 |
| bf16 autocast 在 3080 不稳定 | 保留 `--dtype fp32` 开关；autocast 失败自动回退 |
| 显存不足 | 10GB 远超 10.7M 参数所需；batch 64 × block 256 远低于上限 |
| 训练太慢 | 3000 步 / batch 64 在 3080 上约 10–15 分钟；可降到 1500 步验证 |
| 测试耗时 | 过拟合测试放 CPU、限 200 步，整体 pytest < 3 分钟 |
| stages 与正式实现不一致 | `test_stages.py` 用同一组权重交叉验证数值一致性 |

## 10. 学习路径说明

阅读顺序：`README` → `docs/00-总览` → `stages/01` → `docs/01` → … 交替进行
（先跑脚本看现象，再读讲解确认原理）。最后读 `gpt/` 看「去掉教学装饰后的正式写法」，
对照 `docs/05` 理解生成与采样。
