from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import torch



def build_static_skill_graph(df: pd.DataFrame, num_skills: int, threshold: int = 2) -> torch.Tensor:
    """
    Build the static knowledge graph described in the paper by counting
    consecutive correctly answered skill transitions.
    """
    counts = np.zeros((num_skills, num_skills), dtype=np.float32)
    for _, group in df.groupby("student_id"):
        skills = group["skill_id"].to_numpy(np.int64)
        correct = group["correct"].to_numpy(np.float32)
        for i in range(len(skills) - 1):
            if correct[i] > 0.5 and correct[i + 1] > 0.5:
                counts[skills[i], skills[i + 1]] += 1.0
    adjacency = (counts >= threshold).astype(np.float32)
    np.fill_diagonal(adjacency, 1.0)
    return torch.from_numpy(adjacency)



def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    degree = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return adj / degree



def masked_shift_targets(correct: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    targets = correct[:, 1:]
    valid_mask = mask[:, 1:]
    return targets, valid_mask
