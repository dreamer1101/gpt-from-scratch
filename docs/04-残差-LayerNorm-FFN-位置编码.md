# 04 · 残差、LayerNorm、FFN、位置编码

一个 Transformer block 有四个零件。`stages/04_block.py` 把前三个单独实现了一遍。

## LayerNorm

对每个 token 的 C 维向量做归一化，再缩放平移：

```
y = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta
```

- `mean/var` 沿最后一维（特征维）统计，每个 token 独立计算，与 batch、序列位置无关。
- `gamma`、`beta` 是可学习参数（初始 1 和 0），让网络自己决定要不要重新缩放。
- `eps=1e-5` 防止除零。

实测输出均值 0、方差 0.999992（`python stages/04_block.py` 打印），
`tests/test_model.py` 里与 `torch.nn.LayerNorm` 逐数值对比，误差 < 1e-6。

**与 BatchNorm 的区别**：BatchNorm 跨 batch 统计，且推理时要维护滑动均值；
LayerNorm 不依赖 batch，序列长度变化也不影响，所以 Transformer 用它。

## 残差连接

```python
x = x + attn(ln1(x))
x = x + ffn(ln2(x))
```

两个作用：

1. **梯度高速路**：反向传播时 `d(x + f(x))/dx = 1 + f'(x)`，梯度可以直接流回浅层，
   不会在几十层里被连乘衰减。
2. **恒等初始化友好**：`stages/04_block.py` 断言「参数全零时输出等于输入」，
   说明残差让 block 从「什么都不做」开始学，而不是从随机映射开始。

## pre-LN vs post-LN

| 结构 | 顺序 | 特点 |
|---|---|---|
| post-LN（原始 Transformer） | `x = LN(x + f(x))` | 需要 warmup 才能稳定训练 |
| **pre-LN（本实现）** | `x = x + f(LN(x))` | 残差路径干净，训练更稳，nanoGPT/GPT-2 都用它 |

区别在归一化放在残差分支内还是残差主干上。pre-LN 的残差主干上没有任何归一化，
梯度回传路径最直接。

## FFN（前馈网络）

```python
nn.Linear(C, 4C) → GELU → nn.Linear(4C, C)
```

逐 token 处理，不跨位置。为什么是 4 倍？这是经验值：先升维到更宽的空间做非线性变换，
再压回 C 维。注意力负责「位置之间」的信息交换，FFN 负责「每个位置内部」的特征加工，
两者交替堆叠。

## 位置编码

注意力本身是置换不变的：把输入顺序打乱，输出只是跟着打乱，模型不知道谁在前谁在后。
所以必须注入位置信息。本实现用**可学习的位置嵌入**：

```python
x = tok_emb(idx) + pos_emb(arange(T))
```

`pos_emb` 是 `nn.Embedding(block_size, n_embd)`，训练时和别的参数一起学。
好处是简单；缺点是只能处理不超过 `block_size` 的序列，且没有外推能力。

**RoPE（旋转位置编码，对比说明，本实现未采用）** 把位置信息编码成对 Q/K 向量的旋转，
使注意力分数只依赖相对距离。优点是天然支持更长上下文外推、没有额外的位置参数。
代价是实现稍复杂。教学版本选择可学习嵌入，是为了把复杂度留给注意力本身。
