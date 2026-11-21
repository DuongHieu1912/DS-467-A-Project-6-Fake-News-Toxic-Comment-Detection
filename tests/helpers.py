"""Synthetic fixtures (no real data needed)."""
import numpy as np
import pandas as pd

from src.config import LABEL_COLS

TOXIC = ["you are an idiot", "shut up you stupid moron", "i hate you damn fool", "go to hell you jerk",
         "what a pathetic loser", "i will kill you", "disgusting filthy muslim idiot"]
CLEAN = ["thanks for the helpful edit", "please see the talk page for sources", "great article well written",
         "i added a reference to the second paragraph", "the muslim community centre opened in 1999",
         "the gay rights movement began in the sixties", "welcome to the project"]


def make_raw_df(n: int = 400, seed: int = 0, toxic_rate: float = 0.2) -> pd.DataFrame:
    """Raw-format Jigsaw-like frame: id, comment_text and six label columns (unique texts)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        toxic = rng.random() < toxic_rate
        base = rng.choice(TOXIC if toxic else CLEAN)
        text = f"{base} number {i}"
        labels = {c: 0 for c in LABEL_COLS}
        if toxic:
            labels["toxic"] = 1
            if rng.random() < 0.4:
                labels["insult"] = 1
        rows.append({"id": f"id{i:05d}", "comment_text": text, **labels})
    return pd.DataFrame(rows)
