"""Central configuration: every script imports paths and constants from here."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
DECISION_THRESHOLD = 0.5  # fixed; never tuned on the test set

# ---- Dataset ---------------------------------------------------------------
LABEL_COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
ID_COL = "id"
TEXT_COL = "comment_text"
TARGET_COL = "label"  # binary: 1 if any of LABEL_COLS == 1

# Public Hugging Face mirror of the original Kaggle Jigsaw train.csv
# (159,571 rows; columns id, comment_text + the six labels).
DATASET_REPO = "jhan21/jigsaw-toxic-comment-classification"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/train.csv"
EXPECTED_RAW_ROWS = 159_571

RAW_PATH = ROOT / "data" / "raw" / "train.csv"
PROCESSED_DIR = ROOT / "data" / "processed"  # train.csv / val.csv / test.csv

# ---- Models ----------------------------------------------------------------
BASELINE_PATH = ROOT / "models" / "baseline" / "tfidf_logreg.joblib"
DISTILBERT_DIR = ROOT / "models" / "distilbert" / "best"
PRETRAINED_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

# ---- Outputs ---------------------------------------------------------------
RESULTS_DIR = ROOT / "results"


def set_seed(seed: int = SEED, use_torch: bool = False) -> None:
    """Seed python, numpy and (optionally) torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if use_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
