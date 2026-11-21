"""Class-weight test runs everywhere. Torch/transformers tests use a tiny randomly initialised
DistilBERT + a tiny local vocab (no downloads) and are SKIPPED when torch/transformers are missing."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import preprocess, train_distilbert
from src.config import TARGET_COL
from src.inference import DistilBertClassifier, ModelNotFoundError, model_dir_ready
from tests.helpers import make_raw_df

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


class ClassWeightTests(unittest.TestCase):
    def test_balanced_weights_from_training_labels(self):
        w = train_distilbert.compute_class_weights([0] * 90 + [1] * 10)
        np.testing.assert_allclose(w, [100 / (2 * 90), 100 / (2 * 10)])
        self.assertGreater(w[1], w[0])

    def test_single_class_raises(self):
        with self.assertRaises(ValueError):
            train_distilbert.compute_class_weights([0, 0, 0])

    def test_missing_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(model_dir_ready(Path(tmp)))
            with self.assertRaises(ModelNotFoundError):
                DistilBertClassifier(Path(tmp))


def build_tiny_model_dir(path: Path) -> None:
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(
        {w for t in make_raw_df(50)["comment_text"] for w in t.lower().split()})
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64, n_layers=1, n_heads=2,
                           max_position_embeddings=64)
    DistilBertForSequenceClassification(cfg).save_pretrained(path)


@unittest.skipUnless(HAS_TORCH, "torch/transformers not installed")
class TorchTests(unittest.TestCase):
    def test_weighted_loss_matches_manual_formula(self):
        import torch
        logits = torch.tensor([[2.0, 0.5], [0.1, 1.2], [1.0, 1.0]])
        labels = torch.tensor([0, 1, 1])
        w = train_distilbert.compute_class_weights([0, 0, 0, 1])
        loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float))(logits, labels)
        logp = torch.log_softmax(logits, dim=-1)
        wt = torch.tensor(w, dtype=torch.float)[labels]
        manual = -(wt * logp[torch.arange(3), labels]).sum() / wt.sum()
        self.assertAlmostEqual(loss.item(), manual.item(), places=5)

    def test_tiny_training_save_load_inference(self):
        df, _ = preprocess.clean(make_raw_df(80, toxic_rate=0.3))
        parts = preprocess.split(df)
        with tempfile.TemporaryDirectory() as tmp:
            tiny, out = Path(tmp) / "tiny", Path(tmp) / "out" / "best"
            build_tiny_model_dir(tiny)
            summary = train_distilbert.run_training(parts["train"], parts["val"], out, model_name=str(tiny),
                                                    epochs=1, batch_size=8, max_length=16, device="cpu",
                                                    log=lambda *_: None)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertTrue(model_dir_ready(out))
            self.assertTrue((out / "training_meta.json").exists())
            clf = DistilBertClassifier(out, device="cpu")
            probs = clf.predict_proba(parts["test"]["comment_text"].tolist())
            self.assertEqual(probs.shape, (len(parts["test"]),))
            self.assertTrue(((probs >= 0) & (probs <= 1)).all())


if __name__ == "__main__":
    unittest.main()
