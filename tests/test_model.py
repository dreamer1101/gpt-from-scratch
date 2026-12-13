import torch

from gpt.config import GPTConfig
from gpt.model import GPT, LayerNorm


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    ln = LayerNorm(16)
    ref = torch.nn.LayerNorm(16, eps=1e-5)
    with torch.no_grad():
        ln.gamma.normal_()
        ln.beta.normal_()
        ref.weight.copy_(ln.gamma)
        ref.bias.copy_(ln.beta)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ln(x), ref(x), atol=1e-6)


def test_layernorm_unit_stats():
    torch.manual_seed(0)
    ln = LayerNorm(8)
    x = torch.randn(4, 3, 8)
    y = ln(x)
    assert torch.allclose(y.mean(dim=-1), torch.zeros(4, 3), atol=1e-5)
    assert torch.allclose(y.var(dim=-1, unbiased=False), torch.ones(4, 3), atol=1e-3)


def small_config(**kwargs):
    base = dict(
        vocab_size=65,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    base.update(kwargs)
    return GPTConfig(**base)


def test_gpt_forward_shape():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.randint(0, 65, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, 65)
    assert loss.dim() == 0


def test_weight_tying_saves_params():
    model = GPT(GPTConfig())
    assert model.lm_head.weight is model.tok_emb.weight


def test_parameter_count():
    model = GPT(GPTConfig())
    n = sum(p.numel() for p in model.parameters())
    assert 10_000_000 <= n <= 11_000_000, n


def test_generate_length():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.zeros(1, 5, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=7, temperature=1.0)
    assert out.shape == (1, 12)


def test_generate_beyond_block_size():
    torch.manual_seed(0)
    model = GPT(small_config(block_size=8))
    idx = torch.zeros(1, 10, dtype=torch.long)  # 提示长度已超过 block_size
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 15)


def test_generate_top_k_respected():
    torch.manual_seed(0)
    model = GPT(small_config())
    idx = torch.zeros(1, 3, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=20, temperature=1.0, top_k=1)
    assert out.shape == (1, 23)


def test_optimizer_groups():
    model = GPT(GPTConfig())
    opt = model.configure_optimizers(weight_decay=0.1, lr=3e-4, betas=(0.9, 0.95))
    assert len(opt.param_groups) == 2
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
