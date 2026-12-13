import json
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
    assert (tmp_path / "loss.png").exists()
    ckpt = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)
    assert set(ckpt) == {"model", "config", "chars"}
    assert ckpt["config"]["n_layer"] == 2
    assert "val" in result["final"]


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


def test_train_saves_best_checkpoint(tmp_path):
    from gpt.train import train

    class Args:
        steps = 5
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
        eval_iters = 2
        device = "cpu"
        seed = 0
        data = "input.txt"
        out = str(tmp_path / "model.pt")
        log = str(tmp_path / "log.json")
        plot = str(tmp_path / "loss.png")
        save_best = True

    result = train(Args())
    best = tmp_path / "model_best.pt"
    assert best.exists(), "开启 save_best 后应额外保存 val 最优的 checkpoint"
    ckpt = torch.load(best, map_location="cpu", weights_only=True)
    assert set(ckpt) == {"model", "config", "chars"}
    logged = json.loads((tmp_path / "log.json").read_text(encoding="utf-8"))
    assert result["best_val"] == min(r["val"] for r in logged)
