# 从零实现 GPT（tiny Shakespeare + 中文《西游记》）

从零手写一个 decoder-only Transformer（GPT 结构），包含**英文版与中文版**两个模型：

- 英文：tiny Shakespeare 字符级语料（vocab 65），3000 步训到 **val loss 1.4849**；
- 中文：《西游记》单书（725,943 字，vocab 4,427）**val loss 4.2816**；
  扩语料三书合计（2,191,647 字，vocab 5,985）**val loss 4.2585**。

核心层全部手写，没用 `nn.MultiheadAttention`、`nn.Transformer*`、`nn.LayerNorm` 或 HuggingFace。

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

# 3) 生成（英文）
python -m gpt.sample --prompt "ROMEO:" --max_new_tokens 500

# 3b) 中文版：生成语料（首次）→ 训练 → 生成
python scripts/build_xiyouji.py
python -m gpt.train --data xiyouji.txt --dropout 0.2 --weight_decay 0.2 --save_best \
    --out ckpt/model_zh.pt --log docs/train_log_zh.json --plot docs/loss_zh.png
python -m gpt.sample --ckpt ckpt/model_zh_best.pt --prompt "却说" --max_new_tokens 300 \
    --out docs/samples_zh.txt

# 3c) 中文扩语料（三国+水浒+西游，约 219 万字）
python scripts/build_classics.py
python -m gpt.train --data classics.txt --dropout 0.2 --weight_decay 0.2 --save_best \
    --out ckpt/model_classics.pt --log docs/train_log_classics.json --plot docs/loss_classics.png
python -m gpt.sample --ckpt ckpt/model_classics_best.pt --prompt "玄德曰" --max_new_tokens 300 \
    --out docs/samples_classics.txt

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
| [docs/07-中文版西游记.md](docs/07-中文版西游记.md) | 中文语料、词表、过拟合对照实验与生成样例 |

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
├── tests/               # pytest：形状/因果性/数值等价/过拟合/训练 smoke/中文
├── docs/                # 中文讲解 + 数据流图 + loss 曲线 + 生成样例
├── scripts/             # draw_dataflow.py、build_xiyouji.py、build_classics.py
├── input.txt            # tiny Shakespeare（1,115,394 字符，vocab 65）
├── xiyouji.txt          # 《西游记》100 回（725,943 字符，vocab 4,427）
├── classics.txt         # 三国+水浒+西游（2,191,647 字符，vocab 5,985）
└── pytest.ini
```

## 模型配置

6 层 / 6 头 / 384 维 / block_size 256 / batch 64 / dropout 0.1，
AdamW（betas 0.9/0.95，wd 0.1），lr 3e-4 + warmup 200 + cosine，grad clip 1.0，bf16。

## 验收结果（本机实测）

**英文版（tiny Shakespeare）**

- [x] `python -m pytest -q` → **26 passed**（英文 22 + 中文 4）
- [x] `stages/01–05` 五个脚本断言全部通过
- [x] 正式训练 3000 步，**508 秒**，最终 val loss **1.4849**（初始 4.2155 ≈ ln65）
- [x] 生成文本具备莎剧格式与词汇（见 `docs/samples.txt`）
- [x] `docs/loss.png` 为实际训练曲线，`docs/train_log.json` 为逐步日志
- [x] 六篇中文讲解文档 + 数据流图齐全

**中文版（《西游记》→ 扩语料《三国演义》+《水浒传》+《西游记》）**

- [x] 单书语料 725,943 字 / 100 回 / 4,427 个唯一字符，初始 loss 8.4601 ≈ ln(4427)
- [x] 正则加强（dropout 0.2 / wd 0.2）训练 3000 步，**429 秒**，最优 val **4.2816**（step 1250）
- [x] 生成文本具备《西游记》对白与章回体特征（见 `docs/samples_zh.txt`）
- [x] 过拟合对照实验：baseline 最优 4.3079 / 最终 4.9165；正则版最优 4.2816 / 最终 4.5071
- [x] 扩语料实验：三书合计 2,191,647 字（5,985 字表），3000 步 **506 秒**，val **4.2585** 且仍在下降
- [ ] 设计目标 val < 4.0 **未达成**（4.2816 → 4.2585）：过拟合已被扩语料消除，剩余瓶颈是
      训练总量与字表大小；详见 [docs/07](docs/07-中文版西游记.md) 第 3、6、7 节

## 设计文档与计划

- 设计：[docs/superpowers/specs/2026-12-13-gpt-from-scratch-design.md](docs/superpowers/specs/2026-12-13-gpt-from-scratch-design.md)
- 计划：[docs/superpowers/plans/2026-12-13-gpt-from-scratch.md](docs/superpowers/plans/2026-12-13-gpt-from-scratch.md)
