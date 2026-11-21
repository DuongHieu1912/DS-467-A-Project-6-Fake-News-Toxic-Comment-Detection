import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate, preprocess
from src.config import TARGET_COL
from tests.helpers import make_raw_df


class EvaluateTests(unittest.TestCase):
    def test_metrics_match_hand_computation(self):
        y = [0, 0, 0, 0, 1, 1, 1, 1]
        p = [0.1, 0.2, 0.6, 0.4, 0.9, 0.8, 0.3, 0.7]  # preds: 0 0 1 0 1 1 0 1
        m = evaluate.compute_metrics(y, p)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (3, 1, 1, 3))
        # both classes: precision=recall=F1=0.75 -> macro-F1 = 0.75
        self.assertAlmostEqual(m["macro_f1"], 0.75)
        # AUC by hand: 16 pos-neg pairs, 14 correctly ordered (0.6 > 0.3 and 0.4 > 0.3 are wrong... verify)
        pos, neg = [0.9, 0.8, 0.3, 0.7], [0.1, 0.2, 0.6, 0.4]
        auc = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
        self.assertAlmostEqual(m["roc_auc"], auc)

    def test_full_evaluation_outputs(self):
        df, _ = preprocess.clean(make_raw_df(800, toxic_rate=0.25))
        test = preprocess.split(df)["test"]
        rng = np.random.default_rng(1)
        y = test[TARGET_COL].values
        good = np.clip(y * 0.8 + rng.normal(0.1, 0.25, len(y)), 0, 1)
        weak = np.clip(y * 0.3 + rng.normal(0.35, 0.3, len(y)), 0, 1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            metrics = evaluate.evaluate_models(test, {"baseline": weak, "distilbert": good}, out)
            self.assertEqual(set(metrics), {"baseline", "distilbert"})
            for f in ["metrics.json", "comparison.csv", "error_summary.json", "bias_analysis.csv",
                      "figures/confusion_matrix_baseline.png", "figures/confusion_matrix_distilbert.png",
                      "figures/roc_curves.png", "errors/baseline_misclassified.csv",
                      "errors/distilbert_misclassified.csv"]:
                self.assertTrue((out / f).exists(), f)
            comp = pd.read_csv(out / "comparison.csv")
            self.assertEqual(sorted(comp["model"]), ["baseline", "distilbert"])
            self.assertTrue({"macro_f1", "roc_auc"} <= set(comp.columns))
            errs = pd.read_csv(out / "errors/baseline_misclassified.csv")
            self.assertEqual(len(errs), metrics["baseline"]["fp"] + metrics["baseline"]["fn"])
            self.assertEqual(set(errs["error_type"]), {"false_positive", "false_negative"})
            bias = pd.read_csv(out / "bias_analysis.csv")
            self.assertIn("muslim/islam", set(bias["group"]))
            self.assertIn("ALL (reference)", set(bias["group"]))

    def test_bias_analysis_counts(self):
        df = pd.DataFrame({
            "comment_text": ["I am a muslim and happy", "muslim idiot", "hello there", "you idiot"],
            "label": [0, 1, 0, 1]})
        bias = evaluate.bias_analysis(df, [0.9, 0.9, 0.1, 0.1], "m").set_index("group")
        row = bias.loc["muslim/islam"]
        self.assertEqual((row["n"], row["n_nontoxic"], row["n_toxic"]), (2, 1, 1))
        self.assertEqual(row["false_positive_rate"], 1.0)  # the non-toxic muslim comment was flagged
        self.assertEqual(row["false_negative_rate"], 0.0)

    def test_length_mismatch_raises(self):
        df = pd.DataFrame({"id": ["a", "b"], "comment_text": ["x", "y"], "label": [0, 1]})
        with self.assertRaises(ValueError):
            evaluate.evaluate_models(df, {"m": np.array([0.1])}, Path(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
