import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import preprocess, train_baseline
from src.config import TARGET_COL, TEXT_COL
from tests.helpers import make_raw_df


class BaselineTests(unittest.TestCase):
    def setUp(self):
        df, _ = preprocess.clean(make_raw_df(600, toxic_rate=0.25))
        self.parts = preprocess.split(df)

    def test_train_save_load_predict(self):
        pipe, report = train_baseline.train_baseline(self.parts["train"], self.parts["val"], min_df=1)
        self.assertIn(report["best_C"], (0.1, 1.0, 10.0))
        self.assertEqual(len(report["trials"]), 3)
        self.assertEqual(pipe.named_steps["clf"].class_weight, "balanced")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m" / "tfidf_logreg.joblib"
            train_baseline.save_baseline(pipe, report, path)
            self.assertTrue(path.exists())
            loaded = train_baseline.load_baseline(path)
        texts = self.parts["test"][TEXT_COL].tolist()
        p1, p2 = pipe.predict_proba(texts), loaded.predict_proba(texts)
        self.assertEqual(p1.shape, (len(texts), 2))
        np.testing.assert_allclose(p1, p2)
        np.testing.assert_allclose(p1.sum(axis=1), 1.0)
        # synthetic data is easily separable -> sanity check that the model learned something
        acc = ((p1[:, 1] >= 0.5).astype(int) == self.parts["test"][TARGET_COL].values).mean()
        self.assertGreater(acc, 0.9)

    def test_missing_model_error(self):
        with self.assertRaises(FileNotFoundError):
            train_baseline.load_baseline(Path("/nonexistent/model.joblib"))


if __name__ == "__main__":
    unittest.main()
