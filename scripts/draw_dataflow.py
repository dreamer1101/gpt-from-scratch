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
        (x, 0.25),
        1.5,
        0.6,
        boxstyle="round,pad=0.05",
        facecolor="#eef4ff",
        edgecolor="#4a6fa5",
    )
    ax.add_patch(box)
    ax.text(x + 0.75, 0.55, label, ha="center", va="center", fontsize=8)
    if i < len(STEPS) - 1:
        ax.annotate(
            "",
            xy=(x + 1.95, 0.55),
            xytext=(x + 1.5, 0.55),
            arrowprops=dict(arrowstyle="->", color="#4a6fa5"),
        )
ax.set_xlim(-0.2, 11.8)
ax.set_ylim(0.1, 1.0)
fig.tight_layout()
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/dataflow.png", dpi=140)
print("saved docs/dataflow.png")
