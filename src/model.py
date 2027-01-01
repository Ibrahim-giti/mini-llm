import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelArgs
import math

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

class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.head_dim = args.head_dim
        self.n_rep = args.n_heads // args.n_kv_heads      # 2
        self.q_proj = nn.Linear(args.dim, args.n_heads * args.head_dim, bias=False)
        self.k_proj = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.v_proj = nn.Linear(args.dim, args.n_kv_heads * args.head_dim, bias=False)
        self.o_proj = nn.Linear(args.n_heads * args.head_dim, args.dim, bias=False)

        # Qwen3 normalizes queries and keys per head, which keeps the attention scores stable
        self.q_norm = RMSNorm(args.head_dim, args.norm_eps)
        self.k_norm = RMSNorm(args.head_dim, args.norm_eps)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape            

        # make q, k, v and split them into heads 
        q = self.q_norm(self.q_proj(x).view(B, T, -1, self.head_dim)).transpose(1, 2) # B, heads, T, 128
        k = self.k_norm(self.k_proj(x).view(B, T, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, -1, self.head_dim).transpose(1, 2)

        # add position information with rope to query and keys only
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # let each key/value head serve two query heads
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # compare every query with every key, q times k transposed, divided by the square root of head_dim
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)      # 

        # tokens must not see the future
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        weights = F.softmax(scores.float() + mask, dim=-1).type_as(q)

        # collect values and join the heads
        out = torch.matmul(weights, v)           # weights times v
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))

class Block(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        """one layer of the model, attention followed by feed-forward"""
        # the names match the weight file so the weights load without renaming
        self.input_layernorm = RMSNorm(args.dim, args.norm_eps)
        self.self_attn = Attention(args)
        self.post_attention_layernorm = RMSNorm(args.dim, args.norm_eps)
        self.mlp = FeedForward(args)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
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

class Transformer(nn.Module):
    """full model construction"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        # lookup table, one learned vector per token in the vocabulary
        self.embed_tokens = nn.Embedding(args.vocab_size, args.dim) #

        self.layers = nn.ModuleList([Block(args) for _ in range(args.n_layers)])

        self.norm = RMSNorm(args.dim, args.norm_eps) # final normalization after having passed all inner layers


        self.lm_head= nn.Linear(args.dim, args.vocab_size, bias=False) # final linear layer before softmax
        self.lm_head.weight = self.embed_tokens.weight

        # calculate once and reused by every layer 
        self.cos, self.sin = precompute_RoPE(args)

    def forward(self, tokens: torch.Tensor):
        # tokens: (batch, seq_len)
        T = tokens.shape[1]
        x = self.embed_tokens(tokens)                   # (batch, seq_len, dim)
        for layer in self.layers:
            x = layer(x, self.cos[:T], self.sin[:T])

        return self.lm_head(self.norm(x))         # (batch, seq_len, vocab_size)

def apply_rope(x, cos, sin):
    # x: (batch, heads, seq_len, head_dim)   cos, sin: (seq_len, head_dim/2)
    a, b = x.chunk(2, dim=-1)      # a = numbers 0-63, b = numbers 64-127
    a_new = a * cos - b * sin
    b_new = b * cos + a * sin
    out = torch.cat([a_new, b_new], dim=-1)
    return out.type_as(x)