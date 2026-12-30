import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

with open("configs/base.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

d_model = cfg["model"]["d_model"]
block_size = cfg["data"]["max_tgt_len"] 
dropout = cfg["model"]["dropout"]

class Head(nn.Module):
    def __init__(self, head_size, is_causal=False):
        super().__init__()
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)
        self.is_causal = is_causal
        self.dropout = nn.Dropout(dropout)
        if is_causal:
            self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        v = self.value(x) # (B, T, head_size)

        score = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        if self.is_causal:
            mask = self.tril[:T, :T]
            score = score.masked_fill(mask == 0, float('-inf'))
        score = F.softmax(score, dim=-1)  # (B, T, T)
        score = self.dropout(score)
        out = score @ v  # (B, T, head_size)

        return out 

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size, is_causal=False):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, is_causal=is_causal) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out

