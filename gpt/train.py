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
    save_best = getattr(args, "save_best", False)
    best_val, best_path = float("inf"), Path(args.out).with_name(
        f"{Path(args.out).stem}_best.pt"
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
            if save_best and stats["val"] < best_val:
                best_val = stats["val"]
                save_checkpoint(model, config, tokenizer, best_path)

    save_checkpoint(model, config, tokenizer, args.out)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text(json.dumps(log, indent=2), encoding="utf-8")
    if args.plot:
        plot_loss(log, args.plot)
    return {
        "final": log[-1],
        "ckpt": args.out,
        "best_val": best_val if save_best else None,
        "best_ckpt": str(best_path) if save_best else None,
    }


def save_checkpoint(model, config, tokenizer, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": asdict(config), "chars": tokenizer.chars},
        path,
    )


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
    p.add_argument(
        "--save_best", action="store_true", help="额外保存 val loss 最优的 checkpoint"
    )
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
