from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
from torch.optim import Adam
from tqdm import tqdm

from config import Config
from data_loader import KTDataModule
from graph_utils import build_static_skill_graph
from model import STDGKT



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: STDGKT, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_probs, all_labels = [], []
    losses = []
    for batch in loader:
        batch = batch.to(device)
        output = model(batch)
        loss_dict = model.compute_loss(output, batch)
        losses.append(float(loss_dict["loss"].item()))

        probs = output.probs[:, :-1]
        labels = batch.correct[:, 1:]
        mask = batch.mask[:, 1:] > 0
        all_probs.append(probs[mask].detach().cpu().numpy())
        all_labels.append(labels[mask].detach().cpu().numpy())

    y_prob = np.concatenate(all_probs) if all_probs else np.array([])
    y_true = np.concatenate(all_labels) if all_labels else np.array([])
    y_pred = (y_prob >= 0.5).astype(np.int64) if len(y_prob) else np.array([])

    metrics = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "acc": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_prob))) if len(y_true) else 0.0,
        "f1": float(f1_score(y_true, y_pred)) if len(y_true) else 0.0,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.data_path:
        cfg.train.data_path = args.data_path
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    out_dir = cfg.ensure_output_dir()
    set_seed(cfg.train.seed)

    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")

    datamodule = KTDataModule(
        csv_path=cfg.train.data_path,
        batch_size=cfg.train.batch_size,
        max_seq_len=cfg.model.max_seq_len,
        num_workers=cfg.train.num_workers,
    )
    train_loader, valid_loader, test_loader, df = datamodule.make_dataloaders(
        valid_ratio=cfg.train.valid_ratio,
        test_ratio=cfg.train.test_ratio,
        seed=cfg.train.seed,
    )

    cfg.model.num_students = len(datamodule.student_map)
    cfg.model.num_questions = len(datamodule.question_map)
    cfg.model.num_skills = len(datamodule.skill_map)

    static_adj = build_static_skill_graph(df, cfg.model.num_skills, cfg.train.graph_threshold)
    model = STDGKT(cfg.model, static_adj).to(device)
    optimizer = Adam(model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay)

    best_auc = -1.0
    best_path = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, cfg.train.num_epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.train.num_epochs}")
        for batch in progress:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss_dict = model.compute_loss(output, batch)
            loss = loss_dict["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            running_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(1, len(train_loader))
        valid_metrics = evaluate(model, valid_loader, device)
        record = {"epoch": epoch, "train_loss": train_loss, **{f"valid_{k}": v for k, v in valid_metrics.items()}}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))

        if valid_metrics["auc"] > best_auc:
            best_auc = valid_metrics["auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "student_map": datamodule.student_map,
                    "question_map": datamodule.question_map,
                    "skill_map": datamodule.skill_map,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)
    print("Test metrics:", json.dumps(test_metrics, ensure_ascii=False, indent=2))

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
