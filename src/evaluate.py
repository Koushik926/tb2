"""Evaluation script for TB detection model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from src.model import build_model
    from src.preprocessing import create_dataloaders
except ModuleNotFoundError:
    from model import build_model
    from preprocessing import create_dataloaders


def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for images, labels, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()

            y_prob.extend(probs.tolist())
            y_true.extend(labels.numpy().astype(int).ravel().tolist())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, thresholds_roc = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    # Youden's J: optimal threshold that maximises sensitivity + specificity
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    optimal_threshold = float(thresholds_roc[optimal_idx])

    # Recompute metrics at optimal threshold
    y_pred_opt = (y_prob >= optimal_threshold).astype(int)
    cm_opt = confusion_matrix(y_true, y_pred_opt)
    tn_o, fp_o, fn_o, tp_o = cm_opt.ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(auc_val),
        "sensitivity": float(tp / (tp + fn + 1e-8)),
        "specificity": float(tn / (tn + fp + 1e-8)),
        # Optimal-threshold metrics (Youden's J)
        "optimal_threshold": round(optimal_threshold, 4),
        "optimal_sensitivity": float(tp_o / (tp_o + fn_o + 1e-8)),
        "optimal_specificity": float(tn_o / (tn_o + fp_o + 1e-8)),
        "optimal_f1": float(f1_score(y_true, y_pred_opt, zero_division=0)),
    }

    return metrics, cm, y_true, y_prob


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "TB"], yticklabels=["Normal", "TB"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc_val:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pr(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    plt.figure(figsize=(5, 4))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main(args: argparse.Namespace) -> None:
    root = Path(args.project_root)
    processed_dir = root / "data" / "processed"
    models_dir = root / "outputs" / "models"
    out_dir = root / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(models_dir / args.model_name, map_location="cpu")
    architecture = checkpoint.get("architecture", "densenet121")
    image_size = checkpoint.get("image_size", 224)

    _, _, test_loader = create_dataloaders(
        train_csv=processed_dir / "train.csv",
        val_csv=processed_dir / "val.csv",
        test_csv=processed_dir / "test.csv",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=image_size,
        use_weighted_sampler=False,
    )

    if args.cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = build_model(architecture=architecture, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics, cm, y_true, y_prob = evaluate_model(model, test_loader, device)

    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    plot_confusion_matrix(cm, out_dir / "confusion_matrix.png")
    plot_roc(y_true, y_prob, out_dir / "roc_curve.png")
    plot_pr(y_true, y_prob, out_dir / "pr_curve.png")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained TB model")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--model-name", type=str, default="best_model.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
