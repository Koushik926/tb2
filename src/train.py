"""Training script for TB detection on chest X-rays."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

try:
    from src.dataset_loader import build_dataset_artifacts
    from src.model import build_model
    from src.preprocessing import create_dataloaders
except ModuleNotFoundError:
    from dataset_loader import build_dataset_artifacts
    from model import build_model
    from preprocessing import create_dataloaders


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["auc_roc"] = 0.0

    return metrics


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    all_probs: List[float] = []
    all_labels: List[int] = []
    running_loss = 0.0

    for images, labels, _ in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        all_probs.extend(probs.detach().cpu().numpy().ravel().tolist())
        all_labels.extend(labels.detach().cpu().numpy().astype(int).ravel().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    metrics["loss"] = epoch_loss
    return metrics


def save_curves(history: Dict[str, List[float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_auc"], label="train")
    plt.plot(history["val_auc"], label="val")
    plt.title("AUC")
    plt.xlabel("Epoch")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close()


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    root = Path(args.project_root)
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    models_dir = root / "outputs" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    _, class_weights = build_dataset_artifacts(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        random_state=args.seed,
        redownload=args.redownload,
        allow_partial=not args.require_both_datasets,
    )

    train_loader, val_loader, _ = create_dataloaders(
        train_csv=processed_dir / "train.csv",
        val_csv=processed_dir / "val.csv",
        test_csv=processed_dir / "test.csv",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        use_weighted_sampler=True,
    )

    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    LOGGER.info("Using device: %s", device)
    model = build_model(architecture=args.architecture, pretrained=True, dropout=args.dropout).to(device)

    pos_weight = torch.tensor([class_weights[1]], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    early_stopping = EarlyStopping(patience=args.patience)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_auc": [],
        "val_auc": [],
    }

    best_val_auc = -1.0
    best_model_path = models_dir / "best_model.pt"

    for epoch in range(args.epochs):
        LOGGER.info("Epoch %d/%d", epoch + 1, args.epochs)

        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_auc"].append(train_metrics["auc_roc"])
        history["val_auc"].append(val_metrics["auc_roc"])

        LOGGER.info(
            "train_loss=%.4f val_loss=%.4f train_auc=%.4f val_auc=%.4f",
            train_metrics["loss"],
            val_metrics["loss"],
            train_metrics["auc_roc"],
            val_metrics["auc_roc"],
        )

        if val_metrics["auc_roc"] > best_val_auc:
            best_val_auc = val_metrics["auc_roc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": args.architecture,
                    "image_size": args.image_size,
                    "val_metrics": val_metrics,
                },
                best_model_path,
            )
            LOGGER.info("Saved best model to %s", best_model_path)

        if early_stopping.step(val_metrics["loss"]):
            LOGGER.info("Early stopping triggered.")
            break

    save_curves(history, models_dir)

    with (models_dir / "train_history.json").open("w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)

    LOGGER.info("Training complete. Best val AUC: %.4f", best_val_auc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TB detection model")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--architecture", type=str, default="densenet121", choices=["densenet121", "resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--redownload", action="store_true")
    parser.add_argument(
        "--require-both-datasets",
        action="store_true",
        help="Fail if either Shenzhen or Montgomery is unavailable.",
    )

    main(parser.parse_args())
