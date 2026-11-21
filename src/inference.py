"""DistilBERT inference shared by evaluation and the Streamlit demo.

torch/transformers are imported lazily so that the rest of the project (and the
tests) work without them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import DISTILBERT_DIR, MAX_LENGTH


class ModelNotFoundError(FileNotFoundError):
    """Raised when the fine-tuned DistilBERT checkpoint has not been trained yet."""


def model_dir_ready(model_dir: Path = DISTILBERT_DIR) -> bool:
    d = Path(model_dir)
    has_weights = any((d / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))
    return d.is_dir() and (d / "config.json").exists() and has_weights


class DistilBertClassifier:
    """Wraps tokenizer + model; `predict_proba` returns P(toxic) as a numpy array."""

    def __init__(self, model_dir: Path = DISTILBERT_DIR, device: str | None = None):
        model_dir = Path(model_dir)
        if not model_dir_ready(model_dir):
            raise ModelNotFoundError(
                f"No trained DistilBERT model found in '{model_dir}'. "
                "Train it first with: python -m src.train_distilbert")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("torch and transformers are required: pip install -r requirements.txt") from exc

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.to(self.device).eval()
        meta_path = model_dir / "training_meta.json"
        self.max_length = MAX_LENGTH
        if meta_path.exists():
            self.max_length = int(json.loads(meta_path.read_text()).get("max_length", MAX_LENGTH))

    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [str(t) for t in texts[i:i + batch_size]]
                enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                     padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()
                       if k in ("input_ids", "attention_mask")}
                logits = self.model(**enc).logits
                probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs) if probs else np.array([])
