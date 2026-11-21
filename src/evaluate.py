"""Evaluate both models on the untouched test split + error and identity-bias analysis.

Usage: python -m src.evaluate
Outputs (results/): metrics.json, comparison.csv, error_summary.json, bias_analysis.csv,
                    errors/<model>_misclassified.csv, figures/*.png
The decision threshold is fixed at 0.5; nothing is tuned on the test set.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve  # noqa: E402

from src.config import (BASELINE_PATH, DECISION_THRESHOLD, DISTILBERT_DIR, ID_COL, LABEL_COLS,
                        PROCESSED_DIR, RESULTS_DIR, TARGET_COL, TEXT_COL)
from src.inference import DistilBertClassifier, ModelNotFoundError, model_dir_ready
from src.preprocess import load_split
from src.train_baseline import load_baseline

# Simple keyword-based identity groups (whole-word, case-insensitive). This is a rough proxy,
# not a ground-truth demographic annotation.
IDENTITY_TERMS = {
    "muslim/islam": ["muslim", "muslims", "islam", "islamic"],
    "jewish": ["jewish", "jew", "jews"],
    "christian": ["christian", "christians"],
    "black": ["black"],
    "white": ["white"],
    "asian": ["asian", "asians"],
    "gay/lesbian/bisexual": ["gay", "gays", "lesbian", "lesbians", "homosexual", "homosexuals", "bisexual"],
    "transgender": ["transgender", "trans"],
    "female": ["woman", "women", "female", "girl", "girls"],
    "male": ["man", "men", "male", "boy", "boys"],
    "atheist": ["atheist", "atheists"],
    "disability": ["disabled", "blind", "deaf", "handicapped"],
}
MIN_SUPPORT = 30  # groups with fewer non-toxic comments are flagged as low-support


def compute_metrics(y_true, y_prob, threshold: float = DECISION_THRESHOLD) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    return {
        "threshold": threshold,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan"),
        "accuracy": float((y_pred == y_true).mean()),
        "toxic_precision": float(prec[0]), "toxic_recall": float(rec[0]), "toxic_f1": float(f1[0]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "n": int(len(y_true)),
    }


def plot_confusion_matrix(metrics: dict, model_name: str, path: Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Non-toxic", "Toxic"])
    ax.set_yticks([0, 1], ["Non-toxic", "Toxic"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {model_name}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curves(y_true, probs_by_model: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, probs in probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, probs):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _top_words(texts: pd.Series, k: int = 15) -> list[list]:
    counter: Counter = Counter()
    for t in texts:
        words = set(re.findall(r"[a-z']{3,}", str(t).lower())) - ENGLISH_STOP_WORDS
        counter.update(words)
    return [[w, c] for w, c in counter.most_common(k)]


def error_analysis(df: pd.DataFrame, probs, model_name: str, out_dir: Path,
                   threshold: float = DECISION_THRESHOLD) -> dict:
    """Export misclassified comments and summarise false positives / false negatives."""
    d = df.copy()
    d["p_toxic"] = np.asarray(probs, dtype=float)
    d["pred"] = (d["p_toxic"] >= threshold).astype(int)
    d["error_type"] = np.select(
        [(d[TARGET_COL] == 0) & (d["pred"] == 1), (d[TARGET_COL] == 1) & (d["pred"] == 0)],
        ["false_positive", "false_negative"], default="correct")
    wrong = d[d["error_type"] != "correct"].copy()
    wrong["confidence_in_wrong_class"] = np.where(wrong["pred"] == 1, wrong["p_toxic"], 1 - wrong["p_toxic"])
    wrong = wrong.sort_values("confidence_in_wrong_class", ascending=False)
    cols = [ID_COL, TEXT_COL, TARGET_COL, "pred", "p_toxic", "error_type", *LABEL_COLS]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrong[cols].to_csv(out_dir / f"{model_name}_misclassified.csv", index=False)

    fp, fn = d[d["error_type"] == "false_positive"], d[d["error_type"] == "false_negative"]
    n_neg, n_pos = int((d[TARGET_COL] == 0).sum()), int((d[TARGET_COL] == 1).sum())
    length = d[TEXT_COL].str.len()
    return {
        "n_false_positive": int(len(fp)), "n_false_negative": int(len(fn)),
        "false_positive_rate": float(len(fp) / n_neg) if n_neg else float("nan"),
        "false_negative_rate": float(len(fn) / n_pos) if n_pos else float("nan"),
        "mean_chars_false_positive": float(length[fp.index].mean()) if len(fp) else None,
        "mean_chars_false_negative": float(length[fn.index].mean()) if len(fn) else None,
        "mean_chars_correct": float(length[d["error_type"] == "correct"].mean()),
        "false_negatives_by_original_label": {c: int(fn[c].sum()) for c in LABEL_COLS},
        "top_words_false_positive": _top_words(fp[TEXT_COL]),
        "top_words_false_negative": _top_words(fn[TEXT_COL]),
    }


def bias_analysis(df: pd.DataFrame, probs, model_name: str,
                  threshold: float = DECISION_THRESHOLD) -> pd.DataFrame:
    """Per identity-term group: how often are NON-toxic comments mentioning the group flagged?"""
    y = df[TARGET_COL].values
    pred = (np.asarray(probs, dtype=float) >= threshold).astype(int)
    rows = []
    groups = {"ALL (reference)": np.ones(len(df), dtype=bool)}
    for group, words in IDENTITY_TERMS.items():
        pattern = r"\b(?:" + "|".join(map(re.escape, words)) + r")\b"
        groups[group] = df[TEXT_COL].str.contains(pattern, case=False, regex=True).values
    for group, mask in groups.items():
        n_neg, n_pos = int(((y == 0) & mask).sum()), int(((y == 1) & mask).sum())
        fp = int(((y == 0) & (pred == 1) & mask).sum())
        fn = int(((y == 1) & (pred == 0) & mask).sum())
        rows.append({
            "model": model_name, "group": group, "n": int(mask.sum()),
            "n_toxic": n_pos, "n_nontoxic": n_neg,
            "toxic_rate": n_pos / mask.sum() if mask.sum() else np.nan,
            "false_positive_rate": fp / n_neg if n_neg else np.nan,
            "false_negative_rate": fn / n_pos if n_pos else np.nan,
            "low_support": n_neg < MIN_SUPPORT or n_pos < MIN_SUPPORT,
        })
    return pd.DataFrame(rows)


def evaluate_models(test_df: pd.DataFrame, probs_by_model: dict[str, np.ndarray], results_dir: Path) -> dict:
    """Compute and save every evaluation artefact for the given {model_name: P(toxic)} dict."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    y = test_df[TARGET_COL].values
    metrics, errors, bias = {}, {}, []
    for name, probs in probs_by_model.items():
        if len(probs) != len(test_df):
            raise ValueError(f"{name}: {len(probs)} predictions for {len(test_df)} test rows")
        metrics[name] = compute_metrics(y, probs)
        plot_confusion_matrix(metrics[name], name, results_dir / "figures" / f"confusion_matrix_{name}.png")
        errors[name] = error_analysis(test_df, probs, name, results_dir / "errors")
        bias.append(bias_analysis(test_df, probs, name))
    if len(set(y)) > 1:
        plot_roc_curves(y, probs_by_model, results_dir / "figures" / "roc_curves.png")

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(metrics).T.rename_axis("model").reset_index().to_csv(results_dir / "comparison.csv", index=False)
    (results_dir / "error_summary.json").write_text(json.dumps(errors, indent=2))
    pd.concat(bias, ignore_index=True).to_csv(results_dir / "bias_analysis.csv", index=False)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--baseline-path", type=Path, default=BASELINE_PATH)
    parser.add_argument("--distilbert-dir", type=Path, default=DISTILBERT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--models", nargs="+", choices=["baseline", "distilbert"],
                        default=["baseline", "distilbert"])
    args = parser.parse_args(argv)

    try:
        test_df = load_split("test", args.data_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    texts = test_df[TEXT_COL].tolist()
    probs: dict[str, np.ndarray] = {}
    if "baseline" in args.models:
        try:
            probs["baseline"] = load_baseline(args.baseline_path).predict_proba(texts)[:, 1]
        except FileNotFoundError as exc:
            print(f"WARNING: {exc}", file=sys.stderr)
    if "distilbert" in args.models:
        if not model_dir_ready(args.distilbert_dir):
            print(f"WARNING: no DistilBERT model in {args.distilbert_dir}. Run: python -m src.train_distilbert",
                  file=sys.stderr)
        else:
            try:
                probs["distilbert"] = DistilBertClassifier(args.distilbert_dir).predict_proba(texts)
            except (ModelNotFoundError, RuntimeError) as exc:
                print(f"WARNING: {exc}", file=sys.stderr)
    if not probs:
        print("ERROR: no trained model available to evaluate.", file=sys.stderr)
        return 1

    metrics = evaluate_models(test_df, probs, args.results_dir)
    print(pd.DataFrame(metrics).T[["macro_f1", "roc_auc", "tn", "fp", "fn", "tp"]].to_string())
    print(f"Saved results to {args.results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
