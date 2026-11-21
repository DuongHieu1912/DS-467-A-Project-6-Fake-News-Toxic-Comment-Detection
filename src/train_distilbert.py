"""Model B: fine-tune distilbert-base-uncased for binary toxicity classification.

* Weighted CrossEntropyLoss; class weights are computed from the training split only.
* After every epoch the model is scored on the validation split; the checkpoint with the
  best validation Macro-F1 is saved (model + tokenizer) to models/distilbert/best.
* Runs on GPU if available, otherwise CPU.

Usage:
    python -m src.train_distilbert
    python -m src.train_distilbert --epochs 2 --batch-size 16 --max-train-samples 5000   # quick trial
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.config import (DECISION_THRESHOLD, DISTILBERT_DIR, MAX_LENGTH, PRETRAINED_NAME,
                        PROCESSED_DIR, SEED, TARGET_COL, TEXT_COL, set_seed)
from src.preprocess import load_split


def compute_class_weights(labels) -> np.ndarray:
    """'Balanced' weights n / (n_classes * count_c), computed from the given (training) labels."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("Both classes must be present in the training labels to compute class weights.")
    return len(labels) / (2.0 * counts)


def make_loader(df: pd.DataFrame, tokenizer, batch_size: int, max_length: int,
                shuffle: bool, seed: int = SEED):
    """DataLoader that tokenises each batch on the fly (dynamic padding)."""
    import torch
    from torch.utils.data import DataLoader

    items = list(zip(df[TEXT_COL].astype(str).tolist(), df[TARGET_COL].astype(int).tolist()))

    def collate(batch):
        texts = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        return enc, labels

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=generator if shuffle else None, num_workers=0)


def evaluate_loader(model, loader, device, loss_fn=None) -> dict:
    """Validation pass: returns loss, Macro-F1 (threshold 0.5) and ROC-AUC."""
    import torch

    model.eval()
    all_probs, all_labels, total_loss = [], [], 0.0
    with torch.no_grad():
        for enc, labels in loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            logits = model(**enc).logits
            if loss_fn is not None:
                total_loss += loss_fn(logits.float(), labels).item() * len(labels)
            all_probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    probs, y = np.concatenate(all_probs), np.concatenate(all_labels)
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    return {"loss": total_loss / max(1, len(y)),
            "macro_f1": float(f1_score(y, preds, average="macro")),
            "roc_auc": float(roc_auc_score(y, probs)) if len(set(y)) > 1 else float("nan")}


def run_training(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path = DISTILBERT_DIR,
                 model_name: str = PRETRAINED_NAME, epochs: int = 2, batch_size: int = 32,
                 lr: float = 2e-5, max_length: int = MAX_LENGTH, warmup_ratio: float = 0.1,
                 weight_decay: float = 0.01, seed: int = SEED, device: str | None = None,
                 log=print) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    set_seed(seed, use_torch=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    log(f"Device: {device} | model: {model_name} | epochs={epochs} batch={batch_size} lr={lr}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    weights = compute_class_weights(train_df[TARGET_COL].values)  # training data only
    log(f"Class weights [non-toxic, toxic]: {weights.round(4).tolist()}")
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))

    train_loader = make_loader(train_df, tokenizer, batch_size, max_length, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, tokenizer, batch_size * 2, max_length, shuffle=False, seed=seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(warmup_ratio * total_steps)

    def lr_lambda(step: int) -> float:  # linear warm-up, then linear decay to 0
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history, best_f1, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        for step, (enc, labels) in enumerate(train_loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)  # weighted CrossEntropyLoss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            n_batches += 1
            if step % 100 == 0:
                log(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / n_batches:.4f}")

        val = evaluate_loader(model, val_loader, device, loss_fn)
        record = {"epoch": epoch, "train_loss": running / max(1, n_batches),
                  **{f"val_{k}": v for k, v in val.items()}}
        history.append(record)
        log(f"Epoch {epoch}: train_loss={record['train_loss']:.4f} val_loss={val['loss']:.4f} "
            f"val_macro_f1={val['macro_f1']:.4f} val_roc_auc={val['roc_auc']:.4f}")

        if val["macro_f1"] > best_f1:  # checkpoint selection: validation Macro-F1 only
            best_f1, best_epoch = val["macro_f1"], epoch
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            (out_dir / "training_meta.json").write_text(json.dumps({
                "base_model": model_name, "max_length": max_length, "best_epoch": epoch,
                "best_val_macro_f1": best_f1, "class_weights": weights.tolist(), "seed": seed}, indent=2))
            log(f"  -> saved new best checkpoint to {out_dir}")

    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history,
               "train_seconds": round(time.time() - start, 1)}
    (out_dir.parent / "training_log.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DISTILBERT_DIR)
    parser.add_argument("--model-name", default=PRETRAINED_NAME)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="random subset of the training split (quick trials only)")
    parser.add_argument("--max-val-samples", type=int, default=None,
                        help="random subset of the validation split (quick trials only)")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("ERROR: torch and transformers are required. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1
    try:
        train_df, val_df = load_split("train", args.data_dir), load_split("val", args.data_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=SEED)
    if args.max_val_samples:
        val_df = val_df.sample(n=min(args.max_val_samples, len(val_df)), random_state=SEED)

    summary = run_training(train_df, val_df, args.out_dir, args.model_name, args.epochs, args.batch_size,
                           args.lr, args.max_length, device=args.device)
    print(f"Done. Best epoch {summary['best_epoch']} (val Macro-F1 {summary['best_val_macro_f1']:.4f}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
