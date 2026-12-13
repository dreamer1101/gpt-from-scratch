# 从零实现 GPT（tiny Shakespeare）

从零手写一个 decoder-only Transformer（GPT 结构），在 tiny Shakespeare 字符级语料上训练
到 **val loss 1.4849**，并生成莎剧风格文本。核心层全部手写，没用 `nn.MultiheadAttention`、
`nn.Transformer*`、`nn.LayerNorm` 或 HuggingFace。

## 环境

- Python 3.12.8
- PyTorch 2.5.1+cu121（CUDA 可用；RTX 3080 10GB 约 8.5 分钟训练完 3000 步）
- matplotlib、pytest（画 loss 曲线、跑测试）

## 快速开始

```bash
# 0) 依赖（已装可跳过）
python -c "import torch, matplotlib, pytest"

# 1) 语料已随仓库提供；若缺失会自动下载
python -m gpt.data

# 2) 训练（默认 3000 步，约 8–15 分钟）
python -m gpt.train

# 3) 生成
python -m gpt.sample --prompt "ROMEO:" --max_new_tokens 500

# 4) 测试
python -m pytest -q
```

## 学习路径（先跑现象，再读原理）

```bash
python stages/01_bigram.py      # 语言模型基线，loss 从 ln(65) 开始
python stages/02_attention.py   # 手写注意力 + 因果 mask
python stages/03_multihead.py   # 多头切分与拼接
python stages/04_block.py       # LayerNorm / 残差 / FFN
python stages/05_gpt.py         # 组装，打印全链路形状
```

配套讲解（建议交替进行）：

| 文档 | 内容 |
|---|---|
| [docs/00-总览-数据流.md](docs/00-总览-数据流.md) | 训练/生成两条链路、张量形状、梯度流向 |
| [docs/01-bigram与交叉熵.md](docs/01-bigram与交叉熵.md) | 交叉熵与 ln(V) |
| [docs/02-注意力机制.md](docs/02-注意力机制.md) | Q/K/V、缩放、因果 mask |
| [docs/03-多头注意力.md](docs/03-多头注意力.md) | 多头与维度变换 |
| [docs/04-残差-LayerNorm-FFN-位置编码.md](docs/04-残差-LayerNorm-FFN-位置编码.md) | block 其余零件 |
| [docs/05-GPT组装与生成.md](docs/05-GPT组装与生成.md) | 生成、采样参数、权重共享 |
| [docs/06-调参与常见坑.md](docs/06-调参与常见坑.md) | 不收敛时先查什么 |

## 目录结构

```
gpt-from-scratch/
├── gpt/                 # 正式实现
│   ├── config.py        # 超参数
│   ├── tokenizer.py     # 字符级 tokenizer（vocab 65）
│   ├── data.py          # 语料下载/划分/batch
│   ├── model.py         # LayerNorm/Head/MultiHead/FFN/Block/GPT
│   ├── train.py         # 训练循环、eval、checkpoint、loss 曲线
│   └── sample.py        # 生成
├── stages/              # 01–05 教学脚本（自包含，带断言）
├── tests/               # pytest：形状/因果性/数值等价/过拟合/训练 smoke
├── docs/                # 中文讲解 + 数据流图 + loss 曲线 + 生成样例
├── scripts/             # draw_dataflow.py
├── input.txt            # tiny Shakespeare（1,115,394 字符，vocab 65）
└── pytest.ini
```

## 模型配置

6 层 / 6 头 / 384 维 / block_size 256 / batch 64 / dropout 0.1，
AdamW（betas 0.9/0.95，wd 0.1），lr 3e-4 + warmup 200 + cosine，grad clip 1.0，bf16。

## 验收结果（本机实测）

- [x] `python -m pytest -q` → **22 passed**
- [x] `stages/01–05` 五个脚本断言全部通过
- [x] 正式训练 3000 步，**508 秒**，最终 val loss **1.4849**（初始 4.2155 ≈ ln65）
- [x] 生成文本具备莎剧格式与词汇（见 `docs/samples.txt`）
- [x] `docs/loss.png` 为实际训练曲线，`docs/train_log.json` 为逐步日志
- [x] 六个中文讲解文档 + 数据流图齐全

## 设计文档与计划

- 设计：[docs/superpowers/specs/2026-12-13-gpt-from-scratch-design.md](docs/superpowers/specs/2026-12-13-gpt-from-scratch-design.md)
- 计划：[docs/superpowers/plans/2026-12-13-gpt-from-scratch.md](docs/superpowers/plans/2026-12-13-gpt-from-scratch.md)
