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
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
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
        chunks.append(
            f"--- sample {i + 1} (T={args.temperature}, top_k={args.top_k}) ---\n{text}\n"
        )
        print(chunks[-1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write("\n".join(chunks))
