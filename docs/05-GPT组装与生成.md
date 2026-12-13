# 05 · 组装 GPT 与生成

## 完整链路

```
ids[B,T]
 ├─ tok_emb(ids)              # 每个字符 id 查一个 C 维向量
 ├─ + pos_emb(arange(T))      # 位置信息
 ├─ N × Block                 # 注意力 + FFN，pre-LN 残差
 ├─ ln_f                      # 最后一个 LayerNorm
 └─ lm_head                   # C → V 的线性层
      → logits[B,T,V]
```

`stages/05_gpt.py` 用 2 层小模型把这条链路打印了一遍：

```
输入 ids： (2, 8)
tok+pos 嵌入： (2, 8, 16)
Block 0 输出： (2, 8, 16)
Block 1 输出： (2, 8, 16)
logits： (2, 8, 65)  loss： 4.5117
```

加载 `ckpt/model.pt` 后，`gpt/sample.py` 每步：

1. 取最后 `block_size` 个 token（位置编码上限）；
2. 前向得到 `[1, T, V]`，只取最后一个位置 `logits[-1]`；
3. 除以 temperature，可选的 top-k 截断；
4. softmax 后按概率采样一个 id，拼到序列末尾。

## 采样参数

- **temperature**：缩放到 logits 的「温度」。`T→0` 时分布趋向 one-hot（永远选最可能的字符，
  文本重复、呆板）；`T=1` 保留模型原始分布；`T>1` 更随机、更容易胡言乱语。
- **top_k**：只保留概率最高的 k 个字符再重新归一化。`k=1` 等价于贪心解码（确定性强，
  但容易陷入循环）；本训练用 `k=50`，既去掉小概率噪声，又保留多样性。

## 权重共享

`lm_head.weight = tok_emb.weight`：输入 embedding 和输出分类头共用同一个 `[65, 384]` 矩阵。
动机有两点：参数量更省（模型原本就小，共享省 2.5 万参数）；语义上「字符→向量」和
「向量→字符」是同一张表的两个方向，共享让两者互相约束。

## 真实训练结果

配置：6 层 / 6 头 / 384 维 / block 256 / batch 64，3000 步，3080 上 508 秒。

| 指标 | 数值 |
|---|---|
| 参数量 | 10.75M |
| 初始 val loss | 4.2155（ln 65 ≈ 4.1744） |
| 最终 val loss | **1.4849** |
| 最优 val loss | 1.4742（step 2750） |
| train loss | 1.0410 |

loss 曲线见 `loss.png`。train 与 val 在 1000 步后开始分叉，最终差距约 0.44 是轻微过拟合，
小数据字符级模型上属正常范围。

## 生成的文本（`docs/samples.txt` 原文）

```
ROMEO:
O sweet prince, worthy drops with those writing
That too the other spiles of heaven and so their
That within breathes: for our perbritation
With our country's fair business are worse
To lose that was word; aid up in breasts
```

```
ROMEO:
A common that I would all to bed thee and all thee
Of presence puts myself; it may should be content
...
BENVOLIO:
Madam, as you have done to the heart curse of you,
```

模型已经学到：对白格式（`名字:` 换行）、莎剧词汇（prince, heaven, thee, shalt）、
五音步式的短句节奏。当然也有生造词（`spiles`、`perbritation`），因为字符级模型没有
拼写字典可依。

## 与「会聊天的 GPT」差在哪

本模型只做「字符续写」：没有指令微调、没有 RLHF、没有对话模板，参数量也只有 10.75M
（GPT-3 是 1750 亿）。它证明了架构与训练循环是完整可用的——把数据和规模换掉，
同一套代码就能长成更大的模型。
