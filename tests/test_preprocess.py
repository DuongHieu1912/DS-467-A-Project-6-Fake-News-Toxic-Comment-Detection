import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import preprocess
from src.config import LABEL_COLS, TARGET_COL, TEXT_COL
from tests.helpers import make_raw_df


class PreprocessTests(unittest.TestCase):
    def test_binary_conversion(self):
        df = pd.DataFrame({c: [0, 0, 0] for c in LABEL_COLS})
        df.loc[1, "threat"] = 1
        df.loc[2, ["toxic", "insult", "identity_hate"]] = 1
        self.assertEqual(preprocess.to_binary(df)[TARGET_COL].tolist(), [0, 1, 1])

    def test_clean_missing_and_duplicates(self):
        raw = make_raw_df(50)
        raw.loc[3, TEXT_COL] = np.nan
        raw.loc[4, TEXT_COL] = "   "
        raw.loc[5, "toxic"] = np.nan
        raw.loc[6, TEXT_COL] = raw.loc[7, TEXT_COL]  # exact duplicate text
        df, stats = preprocess.clean(raw)
        self.assertEqual(stats["raw_rows"], 50)
        self.assertEqual(len(df), 50 - 3 - 1)  # NaN text, blank text, NaN label, one duplicate
        self.assertFalse(df[TEXT_COL].duplicated().any())
        self.assertTrue(set(df[TARGET_COL].unique()) <= {0, 1})

    def test_missing_columns_raises(self):
        with self.assertRaises(ValueError):
            preprocess.clean(pd.DataFrame({"comment_text": ["a"]}))

    def test_split_ratios_stratified_no_leakage_deterministic(self):
        df, _ = preprocess.clean(make_raw_df(1000, toxic_rate=0.1))
        parts = preprocess.split(df)
        preprocess.check_no_leakage(parts)
        n = len(df)
        self.assertAlmostEqual(len(parts["train"]) / n, 0.70, delta=0.01)
        self.assertAlmostEqual(len(parts["val"]) / n, 0.15, delta=0.01)
        self.assertAlmostEqual(len(parts["test"]) / n, 0.15, delta=0.01)
        self.assertEqual(sum(len(p) for p in parts.values()), n)
        rate = df[TARGET_COL].mean()
        for p in parts.values():
            self.assertAlmostEqual(p[TARGET_COL].mean(), rate, delta=0.02)
        again = preprocess.split(df)
        self.assertTrue(parts["test"]["id"].equals(again["test"]["id"]))

    def test_leakage_check_detects_overlap(self):
        df, _ = preprocess.clean(make_raw_df(100))
        with self.assertRaises(AssertionError):
            preprocess.check_no_leakage({"train": df.iloc[:60], "test": df.iloc[50:]})

    def test_run_saves_valid_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "train.csv"
            make_raw_df(300).to_csv(raw, index=False)
            out = Path(tmp) / "processed"
            preprocess.run(raw, out)
            for name in ("train", "val", "test"):
                d = preprocess.load_split(name, out)
                self.assertTrue(set(d[TARGET_COL].unique()) <= {0, 1})
                self.assertIn(TEXT_COL, d.columns)
            self.assertTrue((out / "split_stats.json").exists())
            with self.assertRaises(FileNotFoundError):
                preprocess.load_split("train", Path(tmp) / "nope")


if __name__ == "__main__":
    unittest.main()
