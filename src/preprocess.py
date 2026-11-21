"""Clean the raw Jigsaw data, convert to binary labels and make stratified 70/15/15 splits.

Usage: python -m src.preprocess
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (ID_COL, LABEL_COLS, PROCESSED_DIR, RAW_PATH, SEED,
                        TARGET_COL, TEXT_COL)


def to_binary(df: pd.DataFrame) -> pd.DataFrame:
    """0 = all six labels are 0, 1 = at least one label is 1."""
    out = df.copy()
    out[TARGET_COL] = (out[LABEL_COLS].sum(axis=1) > 0).astype(int)
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Handle missing values, strip whitespace, drop exact duplicate comments."""
    required = [ID_COL, TEXT_COL, *LABEL_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing columns: {missing}")
    stats = {"raw_rows": int(len(df))}
    df = df[required].copy()

    df = df.dropna(subset=[TEXT_COL])
    for col in LABEL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=LABEL_COLS)
    df = df[df[LABEL_COLS].isin([0, 1]).all(axis=1)].copy()
    df[LABEL_COLS] = df[LABEL_COLS].astype(int)

    # Only strip surrounding whitespace: case, punctuation and emojis are kept.
    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df = df[df[TEXT_COL] != ""]
    stats["after_missing_removed"] = int(len(df))

    # Exact duplicate comment texts are removed (keep first) BEFORE splitting,
    # so the same text can never appear in two different splits (no leakage).
    df = df.drop_duplicates(subset=[TEXT_COL], keep="first")
    stats["after_dedup"] = int(len(df))

    df = to_binary(df).reset_index(drop=True)
    return df, stats


def split(df: pd.DataFrame, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified 70% / 15% / 15% split on the binary label."""
    train, temp = train_test_split(df, test_size=0.30, stratify=df[TARGET_COL], random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp[TARGET_COL], random_state=seed)
    parts = {"train": train, "val": val, "test": test}
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def check_no_leakage(parts: dict[str, pd.DataFrame]) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(parts[a][ID_COL]) & set(parts[b][ID_COL]):
                raise AssertionError(f"Leakage: ids shared between {a} and {b}")
            if set(parts[a][TEXT_COL]) & set(parts[b][TEXT_COL]):
                raise AssertionError(f"Leakage: texts shared between {a} and {b}")


def run(raw_path: Path = RAW_PATH, out_dir: Path = PROCESSED_DIR, seed: int = SEED) -> dict:
    if not Path(raw_path).exists():
        raise FileNotFoundError(f"{raw_path} not found. Run: python -m src.download_data")
    raw = pd.read_csv(raw_path)
    df, stats = clean(raw)
    parts = split(df, seed)
    check_no_leakage(parts)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(out_dir / f"{name}.csv", index=False)
        stats[f"{name}_rows"] = int(len(part))
        stats[f"{name}_toxic_rate"] = round(float(part[TARGET_COL].mean()), 4)
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_split(name: str, data_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    path = Path(data_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.preprocess")
    return pd.read_csv(path, keep_default_na=False)  # texts are already cleaned; keep literal 'NA' etc.


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    try:
        stats = run(args.raw, args.out_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
