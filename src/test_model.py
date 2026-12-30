import torch
import torch.nn as nn
from model import RMSNorm

def test_rmsnorm_matches_pytorch():
    x = torch.randn(2, 5, 64) * 50
    expected = nn.RMSNorm(64, eps=1e-6)(x)
    assert torch.allclose(RMSNorm(64, 1e-6)(x), expected, atol=1e-5)  
