# eval_compare.py
"""
Evaluates BOTH baseline and fine-tuned models and compares results.

Models checked:
 - models/mobilenet_model.h5
 - models/mobilenet_finetuned.h5

Outputs saved under:
 eval_outputs/baseline/
 eval_outputs/finetuned/
 eval_outputs/comparison/

Run:
    python eval_compare.py
"""

from pathlib import Path
import numpy as np
import json
import csv
from PIL import Image
import matplotlib.pyplot as plt
import sys
import math

# Try seaborn; fallback if not installed
try:
    import seaborn as sns
    HAS_SNS = True
except Exception:
    HAS_SNS = False

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, auc
)

# -----------------------------------------
# CONFIG
# -----------------------------------------
MODELS = {
    "baseline": Path("models/mobilenet_model.h5"),
    "finetuned": Path("models/mobilenet_finetuned.h5")
}
VAL_DIR = Path("data/val")
IMG_SIZE = (224, 224)
THRESHOLD = 0.5
OUT_BASE = Path("eval_outputs")
# -----------------------------------------

OUT_BASE.mkdir(exist_ok=True)

def load_and_preprocess(path: Path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    return arr

def evaluate_model(model_path: Path, model_name: str):
    """Runs evaluation for one model and saves outputs. Returns dict with details."""
    from tensorflow.keras.models import load_model

    print(f"\n==============================")
    print(f" Evaluating: {model_name}")
    print(f"==============================")

    if not model_path.exists():
        print(f"Model {model_name} not found at {model_path}")
        return None

    out_dir = OUT_BASE / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model:", model_path)
    model = load_model(str(model_path), compile=False)

    y_true, y_pred, y_scores, paths = [], [], [], []

    # Labels: melanoma=0, non_melanoma=1
    folders = [("melanoma", 0), ("non_melanoma", 1)]

    for folder_name, true_label in folders:
        folder = VAL_DIR / folder_name
        images = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png")))
        for p in images:
            x = load_and_preprocess(p)
            raw = float(model.predict(np.expand_dims(x, 0))[0][0])
            # raw is model's sigmoid output for class1 (non_melanoma)
            pred = 1 if raw >= THRESHOLD else 0
            y_true.append(true_label)
            y_pred.append(pred)
            y_scores.append(raw)
            paths.append(str(p))

    if len(y_true) == 0:
        print("No validation data found.")
        return None

    # Convert to numpy
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # ROC / PR
    try:
        roc_auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        roc_auc = float("nan")
    try:
        precision_vals, recall_vals, pr_th = precision_recall_curve(y_true, y_scores)
        pr_auc = float(auc(recall_vals, precision_vals))
    except Exception:
        precision_vals, recall_vals, pr_th = None, None, None
        pr_auc = float("nan")

    # Print results
    print(f"\n--- Results: {model_name} ---")
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1 Score :", f1)
    print("ROC AUC  :", roc_auc)
    print("PR  AUC  :", pr_auc)
    print("Confusion Matrix:")
    print(cm)

    # Save numeric summary
    summary = {
        "model": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": roc_auc if not math.isnan(roc_auc) else None,
        "pr_auc": pr_auc if not math.isnan(pr_auc) else None,
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true))
    }
    with open(out_dir / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save predictions CSV
    csv_path = out_dir / "predictions.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "y_true", "y_pred", "prob_non_melanoma"])
        for p, yt, yp, s in zip(paths, y_true, y_pred, y_scores):
            w.writerow([p, int(yt), int(yp), float(s)])

    # Confusion matrix plot (saved)
    plt.figure(figsize=(5,4))
    if HAS_SNS:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["melanoma(0)","non_melanoma(1)"], yticklabels=["melanoma(0)","non_melanoma(1)"])
    else:
        plt.imshow(cm, cmap="Blues")
        plt.colorbar()
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, cm[i,j], ha='center', va='center', color='white' if cm[i,j] > thresh else 'black')
        plt.xticks([0,1], ["melanoma(0)","non_melanoma(1)"])
        plt.yticks([0,1], ["melanoma(0)","non_melanoma(1)"])

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png")
    plt.close()

    # ROC curve (single model)
    if not math.isnan(roc_auc):
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
        plt.plot([0,1],[0,1], "k--")
        plt.title(f"ROC Curve - {model_name}")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.legend()
        plt.grid()
        plt.savefig(out_dir / "roc_curve.png")
        plt.close()

    # PR curve (single model)
    if precision_vals is not None:
        plt.figure(figsize=(6,5))
        plt.plot(recall_vals, precision_vals, label=f"AUC={pr_auc:.4f}")
        plt.title(f"Precision-Recall Curve - {model_name}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.grid()
        plt.savefig(out_dir / "pr_curve.png")
        plt.close()

    # Score histogram
    plt.figure(figsize=(6,4))
    plt.hist(y_scores, bins=40, color='tab:blue', alpha=0.7)
    plt.title(f"Histogram of raw outputs - {model_name}\n(raw = prob_non_melanoma)")
    plt.xlabel("raw (prob_non_melanoma)")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_dir / "score_histogram.png")
    plt.close()

    # Return detailed data for comparison
    return {
        "summary": summary,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_scores": y_scores,
        "paths": paths,
        "out_dir": out_dir
    }


# -----------------------------------------
# RUN COMPARISON
# -----------------------------------------
def compare():
    results = {}

    baseline = evaluate_model(MODELS["baseline"], "baseline")
    finetuned = evaluate_model(MODELS["finetuned"], "finetuned")

    if baseline is None and finetuned is None:
        print("No models found. Exiting.")
        return

    # Collect summaries
    if baseline is not None:
        results["baseline"] = baseline["summary"]
    if finetuned is not None:
        results["finetuned"] = finetuned["summary"]

    # Prepare comparison folder
    compare_out = OUT_BASE / "comparison"
    compare_out.mkdir(parents=True, exist_ok=True)

    # Save comparison json
    compare_json = compare_out / "baseline_vs_finetuned.json"
    with open(compare_json, "w") as f:
        json.dump(results, f, indent=2)

    # Print a neat side-by-side table in console
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    header = ["MODEL"] + [m.upper() for m in metrics]
    row_format = "{:<12}" + "{:>12}" * len(metrics)
    print("\n" + row_format.format(*header))
    print("-" * (12 + 12 * len(metrics)))
    for key in ["baseline", "finetuned"]:
        if key in results:
            row = [key]
            for m in metrics:
                val = results[key].get(m, None)
                row.append(f"{val:.4f}" if (val is not None) else "   N/A")
            print(row_format.format(*row))

    # Save comparison bar chart if both exist
    if "baseline" in results and "finetuned" in results:
        baseline_vals = [results["baseline"].get(m, 0.0) or 0.0 for m in metrics]
        finetuned_vals = [results["finetuned"].get(m, 0.0) or 0.0 for m in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        plt.figure(figsize=(10,6))
        plt.bar(x - width/2, baseline_vals, width, label="Baseline")
        plt.bar(x + width/2, finetuned_vals, width, label="Fine-Tuned")
        plt.xticks(x, metrics)
        plt.ylabel("Score")
        plt.title("Model Comparison: Baseline vs Fine-Tuned")
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(compare_out / "comparison_bar_chart.png")
        plt.close()

        # Combined confusion matrices (side-by-side)
        fig, axs = plt.subplots(1, 2, figsize=(10,4))
        for ax, key, res in zip(axs, ["baseline", "finetuned"], [baseline, finetuned]):
            if res is None:
                ax.axis("off")
                continue
            cm = np.array(res["summary"]["confusion_matrix"])
            if HAS_SNS:
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["mel(0)","non(1)"], yticklabels=["mel(0)","non(1)"])
            else:
                ax.imshow(cm, cmap="Blues")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, cm[i,j], ha='center', va='center', color='white' if cm[i,j] > cm.max()/2 else 'black')
                ax.set_xticks([0,1]); ax.set_xticklabels(["mel(0)","non(1)"])
                ax.set_yticks([0,1]); ax.set_yticklabels(["mel(0)","non(1)"])
            ax.set_title(f"{key} - Confusion")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
        plt.tight_layout()
        fig_path = compare_out / "comparison_confusion_matrices.png"
        fig.savefig(fig_path)
        plt.close()

        # Combined ROC + PR plot
        plt.figure(figsize=(12,5))
        # ROC subplot
        plt.subplot(1,2,1)
        for label, res in [("Baseline", baseline), ("Fine-Tuned", finetuned)]:
            if res is None: continue
            y_true = res["y_true"]
            y_scores = res["y_scores"]
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            try:
                roc_auc = float(res["summary"].get("roc_auc", float("nan")))
            except:
                roc_auc = float("nan")
            plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
        plt.plot([0,1],[0,1],"k--")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve Comparison"); plt.legend(); plt.grid(True)

        # PR subplot
        plt.subplot(1,2,2)
        for label, res in [("Baseline", baseline), ("Fine-Tuned", finetuned)]:
            if res is None: continue
            y_true = res["y_true"]
            y_scores = res["y_scores"]
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_scores)
            try:
                pr_auc = float(res["summary"].get("pr_auc", float("nan")))
            except:
                pr_auc = float("nan")
            plt.plot(recall_vals, precision_vals, label=f"{label} (AUC={pr_auc:.3f})")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve Comparison"); plt.legend(); plt.grid(True)

        combined_path = compare_out / "comparison_roc_pr.png"
        plt.tight_layout()
        plt.savefig(combined_path)
        plt.close()

    print("\nSaved comparison results in:", compare_out.resolve())
    print("Comparison JSON:", compare_json.resolve())

if __name__ == "__main__":
    compare()
