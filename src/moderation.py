"""Proactive moderation policy, identity-bias watch, explainability and unified inference.

Pure Python + numpy (no torch/transformers import at module level), so unit tests
and lightweight deployments run without heavy ML dependencies.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Central keyword-based identity groups (whole-word, case-insensitive).
# Shared with src/evaluate.py as a single source of truth.
IDENTITY_TERMS: dict[str, list[str]] = {
    "muslim/islam": ["muslim", "muslims", "islam", "islamic"],
    "jewish": ["jewish", "jew", "jews"],
    "christian": ["christian", "christians"],
    "black": ["black"],
    "white": ["white"],
    "asian": ["asian", "asians"],
    "gay/lesbian/bisexual": [
        "gay", "gays", "lesbian", "lesbians", "homosexual", "homosexuals", "bisexual",
    ],
    "transgender": ["transgender", "trans"],
    "female": ["woman", "women", "female", "girl", "girls"],
    "male": ["man", "men", "male", "boy", "boys"],
    "atheist": ["atheist", "atheists"],
    "disability": ["disabled", "blind", "deaf", "handicapped"],
}

_IDENTITY_PATTERNS: dict[str, re.Pattern[str]] = {
    group: re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    for group, words in IDENTITY_TERMS.items()
}

DEFAULT_REVIEW_THRESHOLD = 0.40
DEFAULT_BLOCK_THRESHOLD = 0.75

# Lightweight fallback cue list used only when the TF-IDF baseline pipeline
# is not available to provide learned feature weights.
_FALLBACK_CUE_WORDS = {
    "idiot", "idiots", "stupid", "moron", "fool", "loser", "pathetic", "trash",
    "garbage", "hate", "kill", "die", "shut", "dumb", "jerk", "disgusting",
    "filthy", "scum", "useless", "clown", "freak", "bastard", "bitch", "asshole",
    "damn", "hell", "suck", "sucks", "worst", "horrible", "awful", "liar",
    "fraud", "spam", "scam", "nonsense", "ridiculous", "toxic", "abuse",
}

RISK_META: dict[str, dict[str, str]] = {
    "safe": {"label": "An toàn", "label_en": "Safe", "icon": "🟢", "action": "Hiển thị bình thường"},
    "review": {"label": "Cần kiểm duyệt", "label_en": "Needs review", "icon": "🟡", "action": "Tạm ẩn — chuyển hàng đợi"},
    "block": {"label": "Độc hại cao", "label_en": "High risk", "icon": "🔴", "action": "Tự động ẩn & cảnh báo"},
}


@dataclass
class ModerationResult:
    """Result of scoring a single comment through the proactive moderation policy."""

    text: str
    p_toxic: float
    risk_level: str  # "safe" | "review" | "block"
    action: str
    identity_groups: list[str] = field(default_factory=list)
    bias_watch: bool = False
    trigger_terms: list[str] = field(default_factory=list)
    distilbert_prob: float | None = None
    baseline_prob: float | None = None
    model_used: str = "distilbert"

    @property
    def is_flagged(self) -> bool:
        return self.risk_level in ("review", "block")


def detect_identity_groups(text: str) -> list[str]:
    """Return identity-term groups matched in `text` (whole-word, case-insensitive)."""
    if not text:
        return []
    return [group for group, pattern in _IDENTITY_PATTERNS.items() if pattern.search(text)]


def classify_risk(
    p_toxic: float,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
) -> tuple[str, str]:
    """Map P(toxic) to a 3-tier proactive moderation level and action."""
    if review_threshold > block_threshold:
        review_threshold, block_threshold = block_threshold, review_threshold
    if p_toxic >= block_threshold:
        return "block", RISK_META["block"]["action"]
    if p_toxic >= review_threshold:
        return "review", RISK_META["review"]["action"]
    return "safe", RISK_META["safe"]["action"]


def extract_trigger_terms(
    text: str,
    baseline_pipeline: Any | None = None,
    max_terms: int = 6,
) -> list[str]:
    """Return words/tokens in `text` that push a prediction toward toxic.

    If a fitted TF-IDF + Logistic Regression baseline pipeline is available, uses its
    learned positive coefficients. Otherwise falls back to a small static cue set.
    """
    if not text or not text.strip():
        return []

    tokens_in_text = re.findall(r"[a-zA-Z']{2,}", text.lower())
    if not tokens_in_text:
        return []

    if baseline_pipeline is not None:
        try:
            vec = baseline_pipeline.named_steps["tfidf"]
            clf = baseline_pipeline.named_steps["clf"]
            x = vec.transform([text])
            coefs = clf.coef_[0]
            vocab_inv = {idx: tok for tok, idx in vec.vocabulary_.items()}
            scored: list[tuple[float, str]] = []
            for idx, val in zip(x.indices, x.data):
                contrib = float(val * coefs[idx])
                if contrib > 0:
                    term = vocab_inv.get(int(idx), "")
                    if term:
                        scored.append((contrib, term))
            scored.sort(reverse=True)
            seen: list[str] = []
            for _, term in scored:
                if term not in seen:
                    seen.append(term)
                if len(seen) >= max_terms:
                    break
            return seen
        except (AttributeError, KeyError, IndexError, ValueError):
            pass

    seen_fb: list[str] = []
    for tok in tokens_in_text:
        if tok in _FALLBACK_CUE_WORDS and tok not in seen_fb:
            seen_fb.append(tok)
        if len(seen_fb) >= max_terms:
            break
    return seen_fb


def highlight_text_html(
    text: str,
    trigger_terms: list[str],
    identity_groups: list[str] | None = None,
) -> str:
    """Return HTML-escaped comment text with trigger terms & identity terms highlighted."""
    escaped = html.escape(text)
    if not text:
        return escaped

    id_words: list[str] = []
    for grp in identity_groups or []:
        id_words.extend(IDENTITY_TERMS.get(grp, []))

    # Build a single-pass regex to avoid nested span corruption.
    trigger_set = {t.lower() for t in trigger_terms if t.strip()}
    id_set = {w.lower() for w in id_words if w.strip()}

    # Highlight multi-word bigrams first if present
    candidates = sorted(trigger_set | id_set, key=len, reverse=True)
    if not candidates:
        return escaped

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(html.escape(c)) for c in candidates) + r")\b",
        re.IGNORECASE,
    )

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        low = html.unescape(word).lower()
        if low in trigger_set:
            return f'<span class="tok-toxic" title="Từ làm tăng điểm toxic">{word}</span>'
        if low in id_set:
            return f'<span class="tok-identity" title="Từ khóa định danh (Bias Watch)">{word}</span>'
        return word

    return pattern.sub(_repl, escaped)


def demo_heuristic_proba(texts: list[str]) -> np.ndarray:
    """Deterministic lightweight fallback scorer used ONLY in demo mode
    when neither trained DistilBERT nor baseline model is present on disk.
    """
    probs = []
    for text in texts:
        low = str(text).lower()
        words = re.findall(r"[a-z']{2,}", low)
        if not words:
            probs.append(0.02)
            continue
        hits = sum(1 for w in words if w in _FALLBACK_CUE_WORDS)
        score = 0.08 + min(0.86, hits * 0.28)
        if "kill you" in low or "i hate you" in low or "go to hell" in low:
            score = max(score, 0.91)
        if "!" in text and hits > 0:
            score = min(0.97, score + 0.05)
        if text.isupper() and len(text) > 10 and hits > 0:
            score = min(0.98, score + 0.04)
        # Mildly simulate identity-term false-positive sensitivity on ambiguous cues
        if detect_identity_groups(text) and hits == 0 and ("bad" in words or "problem" in words or "controversial" in words):
            score = max(score, 0.48)
        probs.append(float(np.clip(score, 0.01, 0.99)))
    return np.asarray(probs, dtype=float)


class ModerationEngine:
    """Unified scoring wrapper over optional DistilBERT and TF-IDF+LogReg models."""

    def __init__(
        self,
        distilbert: Any | None = None,
        baseline: Any | None = None,
        allow_demo_fallback: bool = False,
    ):
        self.distilbert = distilbert
        self.baseline = baseline
        self.allow_demo_fallback = allow_demo_fallback

    @property
    def available_models(self) -> list[str]:
        models: list[str] = []
        if self.distilbert is not None:
            models.append("distilbert")
        if self.baseline is not None:
            models.append("baseline")
        if not models and self.allow_demo_fallback:
            models.append("demo")
        return models

    @property
    def is_demo_mode(self) -> bool:
        return self.distilbert is None and self.baseline is None and self.allow_demo_fallback

    def predict_batch(
        self,
        texts: list[str],
        mode: str = "auto",
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        block_threshold: float = DEFAULT_BLOCK_THRESHOLD,
    ) -> list[ModerationResult]:
        if not texts:
            return []

        bert_probs: np.ndarray | None = None
        base_probs: np.ndarray | None = None

        if mode in ("auto", "distilbert", "compare") and self.distilbert is not None:
            bert_probs = np.asarray(self.distilbert.predict_proba(texts), dtype=float)
        if mode in ("baseline", "compare") and self.baseline is not None:
            base_probs = np.asarray(self.baseline.predict_proba(texts)[:, 1], dtype=float)
        elif mode == "auto" and bert_probs is None and self.baseline is not None:
            base_probs = np.asarray(self.baseline.predict_proba(texts)[:, 1], dtype=float)

        if bert_probs is None and base_probs is None:
            if not self.allow_demo_fallback:
                raise RuntimeError("No trained model loaded for ModerationEngine.")
            demo_probs = demo_heuristic_proba(texts)
            primary_probs = demo_probs
            primary_name = "demo"
        elif mode == "baseline" and base_probs is not None:
            primary_probs = base_probs
            primary_name = "baseline"
        elif bert_probs is not None:
            primary_probs = bert_probs
            primary_name = "distilbert"
        else:
            primary_probs = base_probs  # type: ignore[assignment]
            primary_name = "baseline"

        results: list[ModerationResult] = []
        for idx, raw_text in enumerate(texts):
            txt = str(raw_text)
            p = float(primary_probs[idx])
            risk, action = classify_risk(p, review_threshold, block_threshold)
            id_groups = detect_identity_groups(txt)
            # Bias Watch triggers when an identity term appears and score is flagged
            # (especially borderline review cases where false positives concentrate).
            bias_watch = bool(id_groups and p >= review_threshold)
            triggers = extract_trigger_terms(txt, self.baseline) if p >= review_threshold else []
            results.append(
                ModerationResult(
                    text=txt,
                    p_toxic=p,
                    risk_level=risk,
                    action=action,
                    identity_groups=id_groups,
                    bias_watch=bias_watch,
                    trigger_terms=triggers,
                    distilbert_prob=float(bert_probs[idx]) if bert_probs is not None else None,
                    baseline_prob=float(base_probs[idx]) if base_probs is not None else None,
                    model_used=primary_name,
                )
            )
        return results
