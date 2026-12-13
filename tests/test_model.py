import torch

from gpt.model import LayerNorm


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
