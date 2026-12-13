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
