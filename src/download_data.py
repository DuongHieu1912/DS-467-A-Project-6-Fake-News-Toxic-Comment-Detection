"""Download the original Jigsaw Toxic Comment training data (no Kaggle login needed).

Usage:
    python -m src.download_data                # download from the public mirror
    python -m src.download_data --force        # re-download
    python -m src.download_data --from-file /path/to/kaggle/train.csv   # offline fallback
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import requests

from src.config import (DATASET_URL, EXPECTED_RAW_ROWS, ID_COL, LABEL_COLS,
                        RAW_PATH, TEXT_COL)


def validate_raw(path: Path, expected_rows: int | None = EXPECTED_RAW_ROWS) -> dict:
    """Check that a CSV has the original Jigsaw schema. Raises ValueError if not."""
    df = pd.read_csv(path)
    required = [ID_COL, TEXT_COL, *LABEL_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is not the Jigsaw train.csv; missing columns: {missing}")
    for col in LABEL_COLS:
        values = set(pd.to_numeric(df[col], errors="coerce").dropna().unique())
        if not values <= {0, 1}:
            raise ValueError(f"Column '{col}' has non-binary values: {sorted(values)[:5]}")
    info = {"rows": int(len(df)), "columns": list(df.columns)}
    if expected_rows is not None and len(df) != expected_rows:
        print(f"WARNING: expected {expected_rows} rows (original Kaggle train.csv) but found {len(df)}.")
    return info


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream a URL to `dest` (via a .part file so a failed download leaves no corrupt file)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)


def ensure_raw_data(dest: Path = RAW_PATH, url: str = DATASET_URL, force: bool = False,
                    from_file: Path | None = None) -> Path:
    if dest.exists() and not force:
        print(f"Raw data already present: {dest}")
    elif from_file is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(from_file, dest)
        print(f"Copied {from_file} -> {dest}")
    else:
        print(f"Downloading {url}")
        try:
            download_file(url, dest)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Download failed: {exc}\nCheck your internet connection, or download train.csv from "
                "https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data and run:\n"
                "  python -m src.download_data --from-file /path/to/train.csv") from exc
    info = validate_raw(dest)
    print(f"Validated: {info['rows']} rows, columns = {info['columns']}")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    parser.add_argument("--from-file", type=Path, default=None, help="copy a local Kaggle train.csv instead")
    parser.add_argument("--out", type=Path, default=RAW_PATH, help="destination CSV path")
    args = parser.parse_args(argv)
    try:
        ensure_raw_data(args.out, force=args.force, from_file=args.from_file)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
