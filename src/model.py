import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelArgs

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

class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs, architecture = "Qwen"):
        super().__init__()

        # hidden_dim = 4* args.dim
        # hidden_dim = int(2*hidden_dim/3)

        ## linear layer names needs to match names Qwen has decided
        if architecture == "Qwen":
            self.gate_proj = nn.Linear(args.dim, args.hidden_dim, bias=False)
            self.up_proj = nn.Linear(args.dim, args.hidden_dim, bias=False)
            self.down_proj= nn.Linear(args.hidden_dim, args.dim, bias=False)

    def forward(self, x:torch.Tensor):
        ## this is the swiGLU
        swish = F.silu(self.gate_proj(x))
        x_V = self.up_proj(x)
        x =  swish * x_V
        x = self.down_proj(x)
        return x


def precompute_RoPE(args: ModelArgs):
    """ Calculated the cos and sin of the rotation angle for every position and pair."""
    # in the paper they say the dimensions of the embeddings must be even
    assert args.head_dim % 2 == 0

    #building the theta parameters
    # theta_i = rope_theta ^(-2(i-1)/dim) for i = [1,2,3..., dim/2]

    #shape: (head_dim / 2)

    theta_numerator = torch.arange(0, args.head_dim, 2).float()
    # shape: head_dim/2
    theta  = 1.0 / args.rope_theta ** (theta_numerator / args.head_dim)
    
    # generate position indices "m"
    m = torch.arange(args.max_seq_len)

    #multiply each theta by each position using the outer product

    # shape is (seq_len) outer_product * (head_dim/2) --> (Seq_len, head_dim/2)
    freqs = torch.outer(m, theta)
    return freqs.cos(), freqs.sin()

def apply_rope(x, cos, sin):
    # x: (batch, heads, seq_len, head_dim)   cos, sin: (seq_len, head_dim/2)
    a, b = x.chunk(2, dim=-1)      # a = numbers 0-63, b = numbers 64-127
    a_new = a * cos - b * sin
    b_new = b * cos + a * sin
    out = torch.cat([a_new, b_new], dim=-1)
    return out.type_as(x)