# Toxic Comment Classification Using DistilBERT with Class Imbalance Handling

This project compares two models for **binary classification of English comments as toxic or non-toxic**, using the Jigsaw Toxic Comment Classification dataset:

* **Model A (baseline):** TF-IDF + Logistic Regression.
* **Model B (main model):** DistilBERT (`distilbert-base-uncased`) fine-tuned with a class-weighted loss.

Besides training and evaluation, the project includes error analysis, identity-bias analysis, and a Streamlit comment-moderation demo.

## Table of contents

1. [Summary of results](#1-summary-of-results)
2. [Problem statement](#2-problem-statement)
3. [Project structure](#3-project-structure)
4. [Setup](#4-setup)
5. [Data](#5-data)
6. [How to run](#6-how-to-run)
7. [Methodology](#7-methodology)
8. [Results](#8-results)
9. [Limitations](#9-limitations)

---

## 1. Summary of results

Evaluated on the test split (23,936 comments, fixed decision threshold 0.5):

| Model | Macro-F1 | ROC-AUC | Toxic-class F1 | Missed (FN) | False alarms (FP) |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.8723 | 0.9674 | 0.7718 | 469 | 693 |
| **DistilBERT (weighted CE)** | **0.9074** | **0.9852** | **0.8347** | **293** | **555** |

DistilBERT outperforms the baseline on every metric: Macro-F1 improves by 0.035, missed toxic comments drop by about 37.5% (469 → 293), and false alarms drop by about 19.9% (693 → 555). Details are in [Section 8](#8-results).

---

## 2. Problem statement

* **Input:** an English comment.
* **Output:** a binary label, `1` = toxic, `0` = non-toxic.
* **Challenge:** toxic comments make up only about **10.17%** of the data. A model that always predicts "non-toxic" would already reach about 89.8% accuracy, so accuracy alone is misleading. The project therefore:
  * handles class imbalance (`class_weight="balanced"` for the baseline, weighted cross-entropy for DistilBERT);
  * uses **Macro-F1** and **ROC-AUC** as the main metrics, together with precision/recall/F1 of the toxic class and confusion matrices.

---

## 3. Project structure

```
.
├── app.py                    # Streamlit demo (loads the trained DistilBERT)
├── requirements.txt          # Dependencies
├── src/
│   ├── config.py             # Paths, constants, seeds (single source of truth)
│   ├── download_data.py      # Download and validate train.csv
│   ├── preprocess.py         # Cleaning, binary labels, train/val/test split
│   ├── train_baseline.py     # Model A: TF-IDF + Logistic Regression
│   ├── train_distilbert.py   # Model B: DistilBERT fine-tuning
│   ├── inference.py          # DistilBERT loading/prediction (used by evaluate + app)
│   └── evaluate.py           # Metrics, plots, error and bias analysis
├── tests/                    # Unit + integration tests (synthetic data, no downloads)
├── data/
│   ├── raw/train.csv         # Downloaded raw data
│   └── processed/            # train.csv, val.csv, test.csv, split_stats.json
├── models/
│   ├── baseline/             # tfidf_logreg.joblib, baseline_report.json
│   └── distilbert/           # best/ (best checkpoint), training_log.json
└── results/
    ├── metrics.json, comparison.csv
    ├── bias_analysis.csv, error_summary.json
    ├── figures/              # confusion matrices, ROC curves
    └── errors/               # misclassified examples
```

> **Note:** in the Git repository, `data/`, `models/` and `results/` are excluded by `.gitignore` because the pipeline regenerates them. The submitted zip **already contains** the data, trained models and results, so evaluation and the demo can be run immediately without retraining.

---

## 4. Setup

**Requirements:** Python 3.9 or newer (the project was run with Python 3.10; 3.10–3.12 recommended). An Internet connection is needed to download the data or the original DistilBERT weights. A GPU is optional but recommended when retraining DistilBERT.

```bash
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

Main libraries: `numpy`, `pandas`, `scikit-learn`, `joblib`, `matplotlib`, `requests`, `torch`, `transformers`, `streamlit`.

For GPU training, install the CUDA build of PyTorch before running `pip install -r requirements.txt` (see <https://pytorch.org/get-started/locally/>).

All commands below are run from the **project root**.

---

## 5. Data

### 5.1 Source

* **Original dataset:** Jigsaw/Conversation AI *Toxic Comment Classification Challenge* (Wikipedia talk-page comments): <https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge>.
* **Automatic download (no Kaggle login required):** the Hugging Face mirror [`jhan21/jigsaw-toxic-comment-classification`](https://huggingface.co/datasets/jhan21/jigsaw-toxic-comment-classification), file `train.csv` (about 69 MB). The download script re-validates the schema after every download.
* **Fallback:** if the mirror is unreachable, download Kaggle's `train.csv` manually and use the `--from-file` option (see Section 6).

### 5.2 Description

* 159,571 comments with columns `id`, `comment_text` and six labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.
* **Binary label used in this project:** `0` if all six labels are 0; `1` if at least one label is 1.
* The official Kaggle test set has no public labels, so the validation and test sets are **carved out of `train.csv`**.

### 5.3 Data split

Stratified by label, `seed = 42`:

| Split | Rows | Toxic rate |
|---|---|---|
| Train (70%) | 111,699 | 10.17% |
| Validation (15%) | 23,936 | 10.17% |
| Test (15%) | 23,936 | 10.17% |

(Figures taken from `data/processed/split_stats.json`.)

### 5.4 Licensing

The Hugging Face mirror has no dataset card. According to the description of the Hugging Face loader for the original competition data, the data is released under CC0, while the underlying comment text is governed by Wikipedia's CC-SA-3.0. Please check the terms yourself before redistributing the data.

> **Content warning:** the data contains vulgar, abusive and discriminatory language. The files in `results/errors/` also contain such comments.

---

## 6. How to run

### 6.1 Quick run using the provided artifacts (recommended for reviewers)

The submitted package already contains the data and trained models, so after the setup in Section 4 you can simply run:

```bash
# Regenerate all metrics, figures, error analysis and bias analysis in results/
python -m src.evaluate

# Launch the web demo
streamlit run app.py

# Run the test suite
python -m unittest discover -s tests -t . -v
```

### 6.2 Run the full pipeline from scratch

Run the steps in order:

**Step 1. Download the data** (saved to `data/raw/train.csv`)

```bash
python -m src.download_data
# Fallback if you downloaded the Kaggle file manually:
python -m src.download_data --from-file path/to/train.csv
```

**Step 2. Preprocess and split** (writes `data/processed/{train,val,test}.csv` and `split_stats.json`)

```bash
python -m src.preprocess
```

**Step 3. Train the baseline** (saves `models/baseline/tfidf_logreg.joblib`)

```bash
python -m src.train_baseline
```

**Step 4. Train DistilBERT** (saves the best checkpoint to `models/distilbert/best/`; the pretrained weights, about 270 MB, are downloaded on first use)

```bash
# Quick trial on a subset to check the environment
python -m src.train_distilbert --max-train-samples 5000 --max-val-samples 1000 --epochs 1

# Full run
python -m src.train_distilbert
```

Useful options: `--epochs` (default 2), `--batch-size` (default 32; lower it if you run out of memory), `--lr` (default 2e-5), `--max-length` (default 128), `--device` (`cuda` or `cpu`, auto-detected by default). On CPU the full run is very slow; a GPU or a reduced `--max-train-samples` is recommended.

**Step 5. Evaluate on the test split**

```bash
python -m src.evaluate
```

If only one model has been trained, the command prints a warning and evaluates the available one. You can select explicitly with `--models baseline` or `--models distilbert`.

**Step 6. Streamlit demo**

```bash
streamlit run app.py
```

Open the address shown in the terminal (usually <http://localhost:8501>), type an English comment and click **Analyze**. The app shows the predicted label, the confidence and P(toxic). If no trained model is found, the app shows an error with the command you need to run.

### 6.3 Tests

```bash
python -m unittest discover -s tests -t . -v
```

The tests use synthetic data and need no downloaded data or models. The DistilBERT tests are skipped automatically if `torch`/`transformers` are not installed.

---

## 7. Methodology

### 7.1 Preprocessing

* Rows with missing text or labels are dropped and surrounding whitespace is stripped.
* Exact duplicate comment texts are removed (first occurrence kept) **before splitting**, so no text appears in two splits. Leakage checks run on ids and on texts. On this dataset the cleaning step removed no additional rows (159,571 rows before and after).
* Case, punctuation and emojis are preserved (normalization is left to each model).

### 7.2 Model A: TF-IDF + Logistic Regression

* TF-IDF with unigrams and bigrams (1–2-grams), at most 50,000 features, `min_df=2`, `sublinear_tf=True`, fitted on the training split only.
* Logistic Regression with `class_weight="balanced"`, `liblinear` solver.
* `C ∈ {0.1, 1, 10}` is chosen by validation Macro-F1. Result: `C = 10` (validation Macro-F1 = 0.8733).

| C | Validation Macro-F1 |
|---|---|
| 0.1 | 0.8159 |
| 1 | 0.8598 |
| **10** | **0.8733** |

### 7.3 Model B: DistilBERT

* Base model `distilbert-base-uncased` with a 2-class classification head.
* Weighted `CrossEntropyLoss` with class weights `n / (2·count_c)` computed **from the training split only**: ≈ 0.557 for the non-toxic class and ≈ 4.918 for the toxic class.
* AdamW optimizer, `lr = 2e-5`, `weight_decay = 0.01`, 10% linear warm-up followed by linear decay, gradient clipping at 1.0.
* Maximum length 128 tokens, batch size 32, 2 epochs, mixed precision on GPU, seed 42.
* The checkpoint with the best **validation Macro-F1** is kept (epoch 2).

| Epoch | Train loss | Val loss | Val Macro-F1 | Val ROC-AUC |
|---|---|---|---|---|
| 1 | 0.2478 | 0.2213 | 0.9003 | 0.9850 |
| **2** | 0.1469 | 0.2283 | **0.9039** | **0.9857** |

Recorded training time: about 939 seconds (≈ 15.7 minutes) for 2 epochs (the hardware configuration was not recorded).

### 7.4 Evaluation protocol

* Both models are scored on the **same untouched test split** with a fixed threshold of 0.5. No threshold tuning and no model selection is done on the test set. The choice of `C` and of the epoch is based on the validation split.
* Metrics: Macro-F1, ROC-AUC, accuracy, precision/recall/F1 of the toxic class, confusion matrix.
* Error analysis: false positives are compared with false negatives.
* Bias analysis: comments containing identity keywords (e.g. *muslim, jewish, gay, black, woman*) are grouped, and the false-positive rate on **non-toxic** comments of each group is compared with the overall rate. A higher rate suggests the model associates the term itself with toxicity.

---

## 8. Results

All numbers below come from `results/metrics.json`, `results/comparison.csv`, `results/error_summary.json` and `results/bias_analysis.csv`. Run `python -m src.evaluate` to regenerate them.

### 8.1 Model comparison on the test split

| Metric | TF-IDF + LogReg | DistilBERT |
|---|---|---|
| Macro-F1 | 0.8723 | **0.9074** |
| ROC-AUC | 0.9674 | **0.9852** |
| Accuracy | 0.9515 | **0.9646** |
| Precision (toxic) | 0.7393 | **0.7941** |
| Recall (toxic) | 0.8073 | **0.8796** |
| F1 (toxic) | 0.7718 | **0.8347** |

Confusion matrices (23,936 samples in total: 21,502 non-toxic and 2,434 toxic):

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| TF-IDF + LogReg | 20,809 | 693 | 469 | 1,965 |
| DistilBERT | 20,947 | 555 | 293 | 2,141 |

**Observations:**

* DistilBERT improves both precision (0.739 → 0.794) and recall (0.807 → 0.880), so there is no trade-off between the two relative to the baseline.
* The false-negative rate (missed toxic comments) drops from 19.3% to 12.0%; the false-positive rate drops from 3.2% to 2.6%.
* ROC-AUC is high for both models (> 0.96), which indicates the task is relatively separable; the larger gap shows up in Macro-F1 and toxic-class F1, which are sensitive to the minority class.

Figures (in `results/figures/`):

| Confusion matrix – Baseline | Confusion matrix – DistilBERT |
|---|---|
| ![Baseline](results/figures/confusion_matrix_baseline.png) | ![DistilBERT](results/figures/confusion_matrix_distilbert.png) |

![ROC curves](results/figures/roc_curves.png)

### 8.2 Error analysis

(`results/error_summary.json`; all misclassified examples are in `results/errors/<model>_misclassified.csv`, most confident errors first.)

| | Baseline | DistilBERT |
|---|---|---|
| False positives (non-toxic flagged as toxic) | 693 | 555 |
| False negatives (toxic missed) | 469 | 293 |
| Mean length of FN (characters) | 386 | 448 |
| Mean length of correct samples (characters) | 393 | 392 |

DistilBERT's false negatives by original label: `toxic` 264, `obscene` 34, `insult` 30, `identity_hate` 15, `threat` 5, `severe_toxic` 0. A comment can carry several labels, so these numbers sum to more than 293.

**Observations:**

* The toxic comments missed by DistilBERT are longer on average (448 characters) than correctly classified ones (392 characters), whereas the baseline shows no such tendency. This may be related to truncation at 128 tokens, but this hypothesis was not directly tested.
* The most frequent words in the errors (`like`, `just`, `don't`, `wikipedia`, `page`, `people`...) are mostly common vocabulary of Wikipedia discussions and do not reveal a clear toxic-keyword pattern.
* Most errors of both models fall under the general `toxic` label, which is the most frequent label in the data.

### 8.3 Identity-bias analysis

(`results/bias_analysis.csv`.) False-positive rate on **non-toxic** comments containing a group's keywords. The overall rate is **2.58%** for DistilBERT and **3.22%** for the baseline.

| Group | Non-toxic comments | FPR – Baseline | FPR – DistilBERT |
|---|---|---|---|
| **Overall (reference)** | 21,502 | 3.22% | 2.58% |
| gay/lesbian/bisexual | 63 | 26.98% | **22.22%** |
| jewish | 178 | 10.67% | 5.62% |
| male | 531 | 10.92% | 7.91% |
| female | 256 | 10.16% | 7.03% |
| black *(low support)* | 140 | 6.43% | 5.00% |
| white | 142 | 6.34% | 2.11% |
| muslim/islam *(low support)* | 165 | 4.85% | 1.82% |
| christian *(low support)* | 128 | 5.47% | 0.78% |

The groups `transgender`, `asian`, `atheist` and `disability` have too few samples (see the `low_support` column in the CSV file) and are not shown in this table.

**Observations:**

* The **gay/lesbian/bisexual** group has the highest FPR for both models (roughly 8–9 times the overall rate). DistilBERT reduces it slightly but does not eliminate the effect. One possible cause is that these words often appear in toxic comments in the data (the toxic rate of this group is 59.6% versus 10.2% overall), so the model learns an association between the keywords and the toxic label.
* The `jewish` group is still above the overall rate (about 2.2 times for DistilBERT).
* For the remaining groups, DistilBERT generally lowers the FPR compared with the baseline; because of the small sample sizes these should be read as tendencies rather than firm conclusions.
* A group may have only a few dozen non-toxic comments, so a handful of errors changes its rate considerably. Groups with `low_support = True` (fewer than 30 toxic or non-toxic comments) should be interpreted with caution.

---

## 9. Limitations

* **Noisy labels:** labels come from crowd raters and may be inconsistent; the data is English-only and Wikipedia-specific, so generalization to social media or other languages is uncertain.
* **Only exact duplicates removed:** near-duplicate comments may still fall into different splits.
* **Bias analysis is only a proxy:** it relies on keyword matching, which can be wrong in context (e.g. *black* as a colour), and many groups have few samples; it is not a demographic audit.
* **Narrow baseline hyperparameter search:** the grid `C ∈ {0.1, 1, 10}` has its best value at the boundary (`C = 10`), so the baseline might improve with larger `C`; the gap between the two models may therefore be slightly overestimated.
* **Single run, single seed (42):** no confidence intervals or statistical tests for the difference between the two models.
* **Maximum length of 128 tokens:** the tail of long comments is truncated.
* **Fixed 0.5 threshold:** not tuned for a particular use case (prioritizing recall or precision).
* **Intended use:** model predictions are decision support for human moderators, not final verdicts.
