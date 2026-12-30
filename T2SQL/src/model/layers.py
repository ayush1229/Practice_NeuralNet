import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from T2SQL.src.model.attention import MultiHeadAttention

with open("configs/base.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

d_model = cfg["model"]["d_model"]
d_ff = cfg["model"]["d_ff"]
dropout = cfg["model"]["dropout"]

class FeedForward(nn.Module):

    def __init__(self, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), #pre-norm layer
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class EncoderBlock(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(num_heads, head_size, is_causal=False)
        self.ffwd = FeedForward(d_ff)

    def forward(self, x):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class DecoderBlock(nn.Module):
    
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(num_heads, head_size, is_causal=True)
        self.cross_attn = MultiHeadAttention(num_heads, head_size, is_causal=False)
        self.ffwd = FeedForward(d_ff)

    def forward(self, x, enc_out):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x), enc_out)
        x = x + self.ffwd(self.ln3(x))
        return x
