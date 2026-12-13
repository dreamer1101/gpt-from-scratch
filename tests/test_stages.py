import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_stage(filename: str):
    path = ROOT / "stages" / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage02_attention_matches_head():
    torch.manual_seed(0)
    stage2 = load_stage("02_attention.py")
    from gpt.model import Head

    head = Head(n_embd=32, head_size=8, block_size=16, dropout=0.0, bias=False).eval()
    x = torch.randn(2, 10, 32)
    out = head(x)
    q, k, v = head.query(x), head.key(x), head.value(x)
    ref, att = stage2.causal_attention(q, k, v)
    assert torch.allclose(out, ref, atol=1e-6)
    assert att.shape == (2, 10, 10)


def test_stage04_layernorm_matches_torch():
    torch.manual_seed(0)
    stage4 = load_stage("04_block.py")
    ln = stage4.LayerNorm(16)
    ref = torch.nn.LayerNorm(16, eps=1e-5)
    with torch.no_grad():
        ln.gamma.normal_()
        ln.beta.normal_()
        ref.weight.copy_(ln.gamma)
        ref.bias.copy_(ln.beta)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ln(x), ref(x), atol=1e-6)
