# English Toxic Comment Classification Using DistilBERT with Class Imbalance Handling

A small, self-contained machine-learning project: binary toxic-comment classification on the
Jigsaw Toxic Comment Classification dataset, comparing a **TF-IDF + Logistic Regression** baseline
with a fine-tuned **DistilBERT** model, plus error/bias analysis and a Streamlit moderation demo.

## 1. Problem statement

Given an English comment, predict whether it is **toxic (1)** or **non-toxic (0)**. Toxic comments
are rare (roughly 10% of the data), so the project deliberately handles class imbalance
(`class_weight="balanced"` for the baseline, weighted cross-entropy for DistilBERT) and reports
Macro-F1 and ROC-AUC rather than accuracy.

## 2. Dataset

* **Original data:** Jigsaw/Conversation AI *Toxic Comment Classification Challenge* (Wikipedia talk-page comments),
  <https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge>.
* **Automatic download (no Kaggle login):** the Hugging Face dataset repo
  [`jhan21/jigsaw-toxic-comment-classification`](https://huggingface.co/datasets/jhan21/jigsaw-toxic-comment-classification),
  file `train.csv`. When this project was prepared, its dataset viewer showed 159,571 rows (the size of the
  original Kaggle `train.csv`) with columns `id, comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate`.
  The downloader re-validates the schema after every download.
* **Licensing:** the mirror has no dataset card. The Hugging Face loader for the original competition data states:
  *"released under CC0, with the underlying comment text being governed by Wikipedia's CC-SA-3.0"*.
  Please check the terms yourself before redistributing. The data is **not** bundled in this repository.
* **Fallback:** if the mirror is unreachable, download Kaggle's `train.csv` yourself and use `--from-file` (see below).
* The official Kaggle test set has no public labels, so validation and test sets are carved out of `train.csv`.

## 3. Methodology

* **Binary label:** `0` = all six original labels are 0; `1` = at least one of the six labels is 1.
* **Cleaning:** rows with missing text or labels are dropped, surrounding whitespace is stripped, and exact duplicate
  comment texts are removed (first occurrence kept) *before* splitting, so no text appears in two splits.
  Case, punctuation and emojis are preserved.
* **Split:** stratified 70% / 15% / 15% (train / validation / test), seed 42. Leakage checks run on ids and texts.
* **Model A (baseline):** TF-IDF (1–2-grams, 50k features, fitted on train only) + Logistic Regression
  (`class_weight="balanced"`). `C ∈ {0.1, 1, 10}` is chosen by validation Macro-F1.
* **Model B (main):** `distilbert-base-uncased` fine-tuned with a 2-class head, weighted `CrossEntropyLoss`
  (weights `n / (2·count_c)` computed from the training split only), AdamW, linear warm-up/decay, max length 128,
  mixed precision on GPU. The checkpoint with the best **validation Macro-F1** is kept.
* **Evaluation:** both models are scored on the same untouched test split with a fixed 0.5 threshold
  (no threshold tuning, no model selection on the test set).

## 4. Project architecture

```
app.py                  Streamlit demo (loads the trained DistilBERT)
src/config.py           paths, constants, seeds (single source of truth)
src/download_data.py    download + validate the Jigsaw train.csv
src/preprocess.py       cleaning, binary labels, stratified splits
src/train_baseline.py   Model A: TF-IDF + Logistic Regression
src/train_distilbert.py Model B: DistilBERT fine-tuning
src/inference.py        DistilBERT loading/prediction (used by evaluate.py and app.py)
src/evaluate.py         metrics, plots, error and identity-bias analysis
tests/                  unit/integration tests (synthetic data, no downloads)
data/raw, data/processed   generated: downloaded and split data
models/                 generated: models/baseline/*.joblib, models/distilbert/best/
results/                generated: metrics, figures, misclassified examples
```

## 5. Installation

Python 3.9+ (3.10–3.12 recommended).

```
python -m venv .venv
```

Activate it (`source .venv/bin/activate` on Linux/macOS, `.venv\Scripts\activate` on Windows), then:

```
pip install -r requirements.txt
```

For GPU training install the CUDA build of PyTorch first (see <https://pytorch.org/get-started/locally/>).
All commands below are run from the project root.

## 6. Run the pipeline

**Download the dataset** (about 69 MB, saved to `data/raw/train.csv`):

```
python -m src.download_data
```

Offline fallback with a manually downloaded Kaggle file:

```
python -m src.download_data --from-file path/to/train.csv
```

**Preprocess** (writes `data/processed/train.csv`, `val.csv`, `test.csv`, `split_stats.json`):

```
python -m src.preprocess
```

**Train the baseline** (saves `models/baseline/tfidf_logreg.joblib`):

```
python -m src.train_baseline
```

**Train DistilBERT** (saves the best checkpoint + tokenizer to `models/distilbert/best/`; downloads the pretrained
weights, about 270 MB, on first use). Quick trial on a subset first, then the full run:

```
python -m src.train_distilbert --max-train-samples 5000 --max-val-samples 1000 --epochs 1
python -m src.train_distilbert
```

Useful options: `--epochs`, `--batch-size` (lower it if you run out of memory), `--lr`, `--max-length`, `--device`.
On CPU the full run is slow; a GPU or a reduced `--max-train-samples` is recommended.

**Evaluate** both models on the test split:

```
python -m src.evaluate
```

If only one model has been trained, evaluate prints a warning and reports the available one
(`--models baseline` or `--models distilbert` selects explicitly).

**Streamlit demo:**

```
streamlit run app.py
```

If the model has not been trained yet, the app shows an error explaining which command to run.

**Run the tests** (synthetic data only; the DistilBERT tests are skipped when torch/transformers are missing):

```
python -m unittest discover -s tests -t . -v
```

## 7. Evaluation outputs (`results/`)

| File | Content |
|---|---|
| `metrics.json`, `comparison.csv` | Macro-F1, ROC-AUC, accuracy, toxic-class P/R/F1, TN/FP/FN/TP per model |
| `figures/confusion_matrix_<model>.png` | confusion matrices |
| `figures/roc_curves.png` | ROC curves of both models |
| `errors/<model>_misclassified.csv` | every false positive / false negative, most confident errors first |
| `error_summary.json` | FP/FN counts and rates, text lengths, FN by original label, frequent words in errors |
| `bias_analysis.csv` | per identity group: false-positive rate on non-toxic comments, false-negative rate |

**Error analysis** compares false positives (non-toxic flagged as toxic) with false negatives (missed toxicity).
**Bias analysis** is a keyword-based proxy: comments containing identity terms (e.g. *muslim, jewish, gay, black, woman*)
are grouped, and the false-positive rate on **non-toxic** comments is compared with the overall rate. A higher rate
suggests the model associates the term itself with toxicity. Groups with fewer than 30 non-toxic or toxic comments
are flagged `low_support`; the keyword matching can be wrong (e.g. *black* as a colour), so treat it as indicative only.

## 8. Results (to be filled in after running the experiments)

Test split, threshold 0.5.

| Model | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| DistilBERT (weighted CE) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

Identity-bias summary (false-positive rate on non-toxic comments): _TBD_

## 9. Limitations

* Labels come from crowd raters and contain noise; the data is Wikipedia-specific, English only.
* Exact-duplicate removal does not catch near-duplicates.
* Keyword-based bias analysis is a rough proxy, not a demographic audit.
* Model predictions are decision support for moderators, not final verdicts.
