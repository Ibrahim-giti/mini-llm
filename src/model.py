import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """
    Implementation of Root Mean Square Layer Normalization

    """
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) # The gamma parameter (learnable scaling parameter for normalization output) 


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, dim)
        h = x.float()  # 32-bit because squaring can overflow in 16-bit

        mean_square = h.pow(2).mean(-1, keepdim=True)  # one mean per token
        norm = h / torch.sqrt(mean_square + self.eps)
        return self.weight * norm.type_as(x)