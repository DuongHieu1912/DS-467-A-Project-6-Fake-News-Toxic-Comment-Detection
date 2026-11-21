"""Model A: TF-IDF + Logistic Regression (class_weight="balanced").

The TF-IDF vocabulary is fitted on the training split only. The regularisation
strength C is selected by validation Macro-F1; the test split is never touched.

Usage: python -m src.train_baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.config import (BASELINE_PATH, DECISION_THRESHOLD, PROCESSED_DIR, SEED,
                        TARGET_COL, TEXT_COL, set_seed)
from src.preprocess import load_split


def train_baseline(train_df: pd.DataFrame, val_df: pd.DataFrame,
                   c_grid=(0.1, 1.0, 10.0), max_features: int = 50_000,
                   ngram_range=(1, 2), min_df: int = 2) -> tuple[Pipeline, dict]:
    """Fit TF-IDF on train, pick C by validation Macro-F1, return (pipeline, report)."""
    set_seed(SEED)
    vec = TfidfVectorizer(lowercase=True, strip_accents="unicode", sublinear_tf=True,
                          ngram_range=ngram_range, max_features=max_features, min_df=min_df)
    x_train = vec.fit_transform(train_df[TEXT_COL])
    x_val = vec.transform(val_df[TEXT_COL])
    y_train, y_val = train_df[TARGET_COL].values, val_df[TARGET_COL].values

    best_clf, best_f1, trials = None, -1.0, []
    for c in c_grid:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="liblinear",
                                 max_iter=1000, random_state=SEED)
        clf.fit(x_train, y_train)
        p_val = clf.predict_proba(x_val)[:, 1]
        f1 = f1_score(y_val, (p_val >= DECISION_THRESHOLD).astype(int), average="macro")
        trials.append({"C": c, "val_macro_f1": round(float(f1), 6)})
        if f1 > best_f1:
            best_clf, best_f1, best_c = clf, f1, c

    pipeline = Pipeline([("tfidf", vec), ("clf", best_clf)])
    report = {"best_C": best_c, "best_val_macro_f1": round(float(best_f1), 6), "trials": trials,
              "n_features": int(len(vec.vocabulary_)), "n_train": int(len(train_df))}
    return pipeline, report


def save_baseline(pipeline: Pipeline, report: dict, path: Path = BASELINE_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    path.with_name("baseline_report.json").write_text(json.dumps(report, indent=2))


def load_baseline(path: Path = BASELINE_PATH) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Baseline model not found at {path}. Run: python -m src.train_baseline")
    return joblib.load(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=BASELINE_PATH)
    parser.add_argument("--max-features", type=int, default=50_000)
    args = parser.parse_args(argv)
    try:
        train_df, val_df = load_split("train", args.data_dir), load_split("val", args.data_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    pipeline, report = train_baseline(train_df, val_df, max_features=args.max_features)
    save_baseline(pipeline, report, args.out)
    print(json.dumps(report, indent=2))
    print(f"Saved baseline to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
