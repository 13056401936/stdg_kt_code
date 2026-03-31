from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, time_dim: int):
        super().__init__()
        self.time_dim = time_dim
        self.frequency = nn.Parameter(torch.randn(time_dim // 2))

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        delta_t = delta_t.unsqueeze(-1)
        freq = self.frequency.view(1, 1, -1)
        phase = delta_t * freq
        emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        if emb.size(-1) < self.time_dim:
            emb = F.pad(emb, (0, self.time_dim - emb.size(-1)))
        return emb


class DecayGate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, prev_state: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
        gamma = torch.exp(-F.softplus(self.linear(prev_state) + self.bias) * delta_t.unsqueeze(-1))
        return gamma * prev_state


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("out_dim must be divisible by num_heads")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.dropout = nn.Dropout(dropout)
        self.q_proj = nn.Linear(in_dim, out_dim)
        self.k_proj = nn.Linear(in_dim, out_dim)
        self.v_proj = nn.Linear(in_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        q = self.q_proj(x).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(n, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(n, self.num_heads, self.head_dim)

        logits = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(self.head_dim)
        mask = (adj > 0).unsqueeze(0)
        logits = logits.masked_fill(~mask, -1e9)
        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("hnm,mhd->nhd", attn, v).reshape(n, self.out_dim)
        out = self.out_proj(out)
        return self.norm(x + out)


class StaticGraphEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int, num_layers: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [GraphAttentionLayer(hidden_dim, hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(self, skill_features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(skill_features)
        for layer in self.layers:
            x = layer(x, adj)
        return x


class DynamicInteractionEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, temporal_dim: int, dropout: float):
        super().__init__()
        self.temporal_encoder = TemporalEncoder(temporal_dim)
        self.input_proj = nn.Linear(input_dim + temporal_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.decay_gate = DecayGate(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, interaction_features: torch.Tensor, delta_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t_feat = self.temporal_encoder(delta_t)
        x = torch.cat([interaction_features, t_feat], dim=-1)
        x = self.input_proj(x)
        seq_out, _ = self.gru(x)

        states = []
        prev = torch.zeros_like(seq_out[:, 0])
        for t in range(seq_out.size(1)):
            decayed = self.decay_gate(prev, delta_t[:, t])
            prev = self.norm(decayed + seq_out[:, t])
            states.append(prev)
        states = torch.stack(states, dim=1)
        states = self.dropout(states)
        return states, t_feat


class AdaptiveFeatureFusion(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, static_feat: torch.Tensor, dynamic_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.gate(torch.cat([static_feat, dynamic_feat], dim=-1)))
        fused = alpha * static_feat + (1.0 - alpha) * dynamic_feat
        fused = self.norm(fused + self.ffn(fused))
        return fused, alpha
