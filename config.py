from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    num_students: int = 5000
    num_skills: int = 200
    num_questions: int = 10000
    skill_embed_dim: int = 64
    question_embed_dim: int = 64
    student_embed_dim: int = 64
    hidden_dim: int = 64
    temporal_dim: int = 16
    gat_heads: int = 8
    gat_layers: int = 2
    dropout: float = 0.2
    beta: float = 0.4
    lambda_consistency: float = 0.5
    lambda_smoothness: float = 0.3
    max_seq_len: int = 200


@dataclass
class TrainConfig:
    data_path: str = "./data/assist09.csv"
    output_dir: str = "./runs/stdg_kt"
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    valid_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    grad_clip: float = 5.0
    device: str = "cuda"
    graph_threshold: int = 2
    print_every: int = 50
    save_best_only: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def ensure_output_dir(self) -> Path:
        out_dir = Path(self.train.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir
