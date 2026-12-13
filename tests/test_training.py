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
