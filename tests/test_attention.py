import torch

from gpt.model import Head


def make_head(block_size=16, n_embd=32, head_size=8):
    torch.manual_seed(0)
    return Head(
        n_embd=n_embd,
        head_size=head_size,
        block_size=block_size,
        dropout=0.0,
        bias=False,
    ).eval()


def test_output_shape():
    head = make_head()
    x = torch.randn(2, 10, 32)
    assert head(x).shape == (2, 10, 8)


def test_causality():
    head = make_head()
    x = torch.randn(2, 10, 32)
    x2 = x.clone()
    x2[:, 4:] += 1.0  # 只改未来位置
    out1, out2 = head(x), head(x2)
    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-6)
    assert not torch.allclose(out1[:, 4:], out2[:, 4:], atol=1e-6)


def test_mask_upper_triangle_is_zero():
    head = make_head()
    _, att = head(torch.randn(1, 8, 32), return_attn=True)
    upper = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
    assert att[0][upper].abs().max().item() == 0.0
    assert torch.allclose(att[0].sum(dim=-1), torch.ones(8), atol=1e-5)
