import torch
import torch.nn as nn
from model import RMSNorm, FeedForward
from config import ModelArgs


def tiny_args():
    """A miniature model, so the tests run instantly."""
    return ModelArgs(
        dim=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32,
        hidden_dim=192, vocab_size=100, norm_eps=1e-6, rope_theta=10000.0,
    )

def test_rmsnorm_matches_pytorch():
    x = torch.randn(2, 5, 64) * 50
    expected = nn.RMSNorm(64, eps=1e-6)(x)
    assert torch.allclose(RMSNorm(64, 1e-6)(x), expected, atol=1e-5)  

def test_feedforward_keeps_shape():
    x = torch.randn(2, 5, 64)         # 2 sentences, 5 tokens, 64 numbers each
    assert FeedForward(tiny_args())(x).shape == x.shape