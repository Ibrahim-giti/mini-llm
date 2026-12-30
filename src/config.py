import json
from dataclasses import dataclass

@dataclass
class ModelArgs:
    dim: int      # length of the embedding vector
    n_layers: int       # number of blocks (attention + feed-forward) in a row
    n_heads: int        # number of query heads
    n_kv_heads: int     # number of key/value heads
    head_dim: int       # length of the query, key and value vectors in each head
    hidden_dim: int     # size that feed-forward expands to before shrinking back
    vocab_size: int     # number of different tokens the model knows
    norm_eps: float     # tiny number in RMSNorm that prevents division by zero
    rope_theta: float   # controls how slowly the slowest RoPE pairs rotate
    max_seq_len: int = 256   # most tokens we allow at once 

    @classmethod
    def from_json(cls, config_path):
        """reads a hugging face config.json and translate its names to fit Modelargs """
        with open(config_path) as f:
            cfg = json.load(f)
        
        return cls(
            dim=cfg["hidden_size"],
            n_layers=cfg["num_hidden_layers"],
            n_heads=cfg["num_attention_heads"],
            n_kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            hidden_dim=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"],
        )