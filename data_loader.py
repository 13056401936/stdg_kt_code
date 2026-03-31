from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


REQUIRED_COLUMNS = [
    "student_id",
    "question_id",
    "skill_id",
    "correct",
    "timestamp",
]


@dataclass
class SequenceBatch:
    student_ids: torch.Tensor
    question_ids: torch.Tensor
    skill_ids: torch.Tensor
    correct: torch.Tensor
    timestamps: torch.Tensor
    delta_t: torch.Tensor
    mask: torch.Tensor

    def to(self, device: torch.device | str) -> "SequenceBatch":
        return SequenceBatch(**{k: v.to(device) for k, v in self.__dict__.items()})


class KTDataset(Dataset):
    def __init__(self, sequences: List[Dict[str, np.ndarray]], max_seq_len: int) -> None:
        self.sequences = sequences
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        item = self.sequences[idx]
        length = min(len(item["skill_id"]), self.max_seq_len)
        out = {}
        for key, value in item.items():
            out[key] = value[:length]
        return out


def _encode_column(values: pd.Series) -> Tuple[np.ndarray, Dict[int, int]]:
    uniques = pd.unique(values)
    mapping = {int(v): i for i, v in enumerate(uniques)}
    encoded = values.map(mapping).astype(np.int64).to_numpy()
    return encoded, mapping


class KTDataModule:
    def __init__(self, csv_path: str, batch_size: int = 32, max_seq_len: int = 200, num_workers: int = 0):
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_workers = num_workers
        self.student_map: Dict[int, int] = {}
        self.question_map: Dict[int, int] = {}
        self.skill_map: Dict[int, int] = {}

    def load_frame(self) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        df = df[REQUIRED_COLUMNS].copy()
        df["student_id"], self.student_map = _encode_column(df["student_id"])
        df["question_id"], self.question_map = _encode_column(df["question_id"])
        df["skill_id"], self.skill_map = _encode_column(df["skill_id"])
        df["correct"] = df["correct"].astype(np.float32)
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)
        return df

    def build_sequences(self, df: pd.DataFrame) -> List[Dict[str, np.ndarray]]:
        sequences: List[Dict[str, np.ndarray]] = []
        for student_id, group in df.groupby("student_id"):
            ts = group["timestamp"].to_numpy(np.int64)
            delta_t = np.zeros_like(ts)
            if len(ts) > 1:
                delta_t[1:] = np.maximum(0, ts[1:] - ts[:-1])
            sequences.append(
                {
                    "student_id": np.full(len(group), int(student_id), dtype=np.int64),
                    "question_id": group["question_id"].to_numpy(np.int64),
                    "skill_id": group["skill_id"].to_numpy(np.int64),
                    "correct": group["correct"].to_numpy(np.float32),
                    "timestamp": ts,
                    "delta_t": delta_t.astype(np.float32),
                }
            )
        return sequences

    def split_sequences(self, sequences: List[Dict[str, np.ndarray]], valid_ratio: float, test_ratio: float, seed: int):
        rng = np.random.default_rng(seed)
        indices = np.arange(len(sequences))
        rng.shuffle(indices)
        n_total = len(indices)
        n_test = math.floor(n_total * test_ratio)
        n_valid = math.floor(n_total * valid_ratio)
        test_idx = indices[:n_test]
        valid_idx = indices[n_test : n_test + n_valid]
        train_idx = indices[n_test + n_valid :]

        def subset(idxs: np.ndarray) -> List[Dict[str, np.ndarray]]:
            return [sequences[int(i)] for i in idxs]

        return subset(train_idx), subset(valid_idx), subset(test_idx)

    def collate_fn(self, batch: List[Dict[str, np.ndarray]]) -> SequenceBatch:
        bsz = len(batch)
        max_len = max(len(x["skill_id"]) for x in batch)
        padded = {
            "student_ids": torch.zeros(bsz, max_len, dtype=torch.long),
            "question_ids": torch.zeros(bsz, max_len, dtype=torch.long),
            "skill_ids": torch.zeros(bsz, max_len, dtype=torch.long),
            "correct": torch.zeros(bsz, max_len, dtype=torch.float32),
            "timestamps": torch.zeros(bsz, max_len, dtype=torch.long),
            "delta_t": torch.zeros(bsz, max_len, dtype=torch.float32),
            "mask": torch.zeros(bsz, max_len, dtype=torch.float32),
        }
        for i, item in enumerate(batch):
            length = len(item["skill_id"])
            padded["student_ids"][i, :length] = torch.from_numpy(item["student_id"])
            padded["question_ids"][i, :length] = torch.from_numpy(item["question_id"])
            padded["skill_ids"][i, :length] = torch.from_numpy(item["skill_id"])
            padded["correct"][i, :length] = torch.from_numpy(item["correct"])
            padded["timestamps"][i, :length] = torch.from_numpy(item["timestamp"])
            padded["delta_t"][i, :length] = torch.from_numpy(item["delta_t"])
            padded["mask"][i, :length] = 1.0
        return SequenceBatch(**padded)

    def make_dataloaders(self, valid_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 42):
        df = self.load_frame()
        sequences = self.build_sequences(df)
        train_seq, valid_seq, test_seq = self.split_sequences(sequences, valid_ratio, test_ratio, seed)

        train_ds = KTDataset(train_seq, self.max_seq_len)
        valid_ds = KTDataset(valid_seq, self.max_seq_len)
        test_ds = KTDataset(test_seq, self.max_seq_len)

        kwargs = dict(batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=self.collate_fn)
        train_loader = DataLoader(train_ds, shuffle=True, **kwargs)
        valid_loader = DataLoader(valid_ds, shuffle=False, **kwargs)
        test_loader = DataLoader(test_ds, shuffle=False, **kwargs)
        return train_loader, valid_loader, test_loader, df
