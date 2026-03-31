from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from modules import StaticGraphEncoder, DynamicInteractionEncoder, AdaptiveFeatureFusion


@dataclass
class ModelOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    static_seq: torch.Tensor
    dynamic_seq: torch.Tensor
    fused_seq: torch.Tensor
    gate: torch.Tensor


class STDGKT(nn.Module):
    def __init__(self, cfg: ModelConfig, static_adj: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("static_adj", static_adj.float())

        self.skill_embedding = nn.Embedding(cfg.num_skills, cfg.skill_embed_dim)
        self.question_embedding = nn.Embedding(cfg.num_questions, cfg.question_embed_dim)
        self.student_embedding = nn.Embedding(cfg.num_students, cfg.student_embed_dim)
        self.response_embedding = nn.Embedding(2, cfg.hidden_dim)

        static_input_dim = cfg.skill_embed_dim
        dynamic_input_dim = cfg.skill_embed_dim + cfg.question_embed_dim + cfg.student_embed_dim + cfg.hidden_dim

        self.static_encoder = StaticGraphEncoder(
            input_dim=static_input_dim,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.gat_heads,
            num_layers=cfg.gat_layers,
            dropout=cfg.dropout,
        )
        self.dynamic_encoder = DynamicInteractionEncoder(
            input_dim=dynamic_input_dim,
            hidden_dim=cfg.hidden_dim,
            temporal_dim=cfg.temporal_dim,
            dropout=cfg.dropout,
        )
        self.fusion = AdaptiveFeatureFusion(cfg.hidden_dim, cfg.dropout)
        self.prediction_head = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, batch) -> ModelOutput:
        skill_table = self.skill_embedding.weight
        static_skill_repr = self.static_encoder(skill_table, self.static_adj)

        skill_seq = self.skill_embedding(batch.skill_ids)
        question_seq = self.question_embedding(batch.question_ids)
        student_seq = self.student_embedding(batch.student_ids)
        response_seq = self.response_embedding(batch.correct.long().clamp(0, 1))

        dynamic_input = torch.cat([skill_seq, question_seq, student_seq, response_seq], dim=-1)
        dynamic_seq, _ = self.dynamic_encoder(dynamic_input, batch.delta_t)

        static_seq = static_skill_repr[batch.skill_ids]
        fused_seq, gate = self.fusion(static_seq, dynamic_seq)

        logits = self.prediction_head(fused_seq).squeeze(-1)
        probs = torch.sigmoid(logits)
        return ModelOutput(
            logits=logits,
            probs=probs,
            static_seq=static_seq,
            dynamic_seq=dynamic_seq,
            fused_seq=fused_seq,
            gate=gate,
        )

    def compute_loss(self, output: ModelOutput, batch) -> Dict[str, torch.Tensor]:
        # Next-step prediction.
        logits = output.logits[:, :-1]
        targets = batch.correct[:, 1:]
        valid_mask = batch.mask[:, 1:]
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pred_loss = (bce * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

        consistency = ((output.static_seq - output.dynamic_seq) ** 2).mean(dim=-1)
        consistency_loss = (consistency * batch.mask).sum() / batch.mask.sum().clamp_min(1.0)

        smoothness = ((output.fused_seq[:, 1:] - output.fused_seq[:, :-1]) ** 2).mean(dim=-1)
        smoothness_loss = (smoothness * batch.mask[:, 1:]).sum() / batch.mask[:, 1:].sum().clamp_min(1.0)

        total = (
            pred_loss
            + self.cfg.lambda_consistency * consistency_loss
            + self.cfg.lambda_smoothness * smoothness_loss
        )
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "consistency_loss": consistency_loss,
            "smoothness_loss": smoothness_loss,
        }
