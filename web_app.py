"""Modern Flask web dashboard for Proactive AI Content Moderation.

Reuses the exact existing models and pipeline (src.inference, src.train_baseline,
src.moderation, src.comment_fetcher) without altering any model logic.

Run:
    python web_app.py
Then open:
    http://localhost:5000
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.comment_fetcher import (
    SAMPLE_ARTICLES,
    CommentFetchError,
    extract_comments_from_url,
)
from src.config import BASELINE_PATH, DISTILBERT_DIR, RESULTS_DIR
from src.inference import DistilBertClassifier, ModelNotFoundError, model_dir_ready
from src.moderation import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    ModerationEngine,
    ModerationResult,
    highlight_text_html,
)
from src.train_baseline import load_baseline

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

LIVE_STREAM_SAMPLES = [
    ("minh_tran", "Really appreciate the clear explanation of class imbalance in this post!"),
    ("angry_troll", "Shut up you stupid idiot, this article is total garbage!"),
    ("sara_wiki", "I added a reliable source discussing muslim history in medieval Europe."),
    ("dev_linh", "Could someone clarify how the validation threshold was selected?"),
    ("anon_99", "You are a pathetic moron and a complete loser, go away!"),
    ("alex_m", "Non-toxic discussions about gay rights sometimes get wrongly flagged by filters."),
    ("reviewer_k", "Great work comparing TF-IDF baseline against DistilBERT on the same split."),
    ("hothead_x", "I hate you all, what a bunch of useless dumb clowns!"),
]

# Fallback metrics from README.md shown only if results/metrics.json is not present locally.
README_FALLBACK_METRICS = {
    "baseline": {
        "macro_f1": 0.8723, "roc_auc": 0.9674, "accuracy": 0.9515,
        "toxic_precision": 0.7393, "toxic_recall": 0.8073, "toxic_f1": 0.7718,
        "tn": 20809, "fp": 693, "fn": 469, "tp": 1965, "n": 23936,
    },
    "distilbert": {
        "macro_f1": 0.9074, "roc_auc": 0.9852, "accuracy": 0.9646,
        "toxic_precision": 0.7941, "toxic_recall": 0.8796, "toxic_f1": 0.8347,
        "tn": 20947, "fp": 555, "fn": 293, "tp": 2141, "n": 23936,
    },
}

README_FALLBACK_BIAS = [
    {"group": "ALL (reference)", "baseline": 3.22, "distilbert": 2.58, "n_nontoxic": 21502},
    {"group": "gay/lesbian/bisexual", "baseline": 26.98, "distilbert": 22.22, "n_nontoxic": 63},
    {"group": "jewish", "baseline": 10.67, "distilbert": 5.62, "n_nontoxic": 178},
    {"group": "male", "baseline": 10.92, "distilbert": 7.91, "n_nontoxic": 531},
    {"group": "female", "baseline": 10.16, "distilbert": 7.03, "n_nontoxic": 256},
    {"group": "black", "baseline": 6.43, "distilbert": 5.00, "n_nontoxic": 140},
    {"group": "white", "baseline": 6.34, "distilbert": 2.11, "n_nontoxic": 142},
    {"group": "muslim/islam", "baseline": 4.85, "distilbert": 1.82, "n_nontoxic": 165},
    {"group": "christian", "baseline": 5.47, "distilbert": 0.78, "n_nontoxic": 128},
]


def _load_engine() -> tuple[ModerationEngine, list[str]]:
    notes: list[str] = []
    distilbert = None
    baseline = None

    if model_dir_ready(DISTILBERT_DIR):
        try:
            distilbert = DistilBertClassifier(DISTILBERT_DIR)
        except (ModelNotFoundError, RuntimeError, Exception) as exc:
            notes.append(f"DistilBERT không tải được: {exc}")
    else:
        notes.append("Chưa tìm thấy checkpoint DistilBERT trong models/distilbert/best.")

    if Path(BASELINE_PATH).exists():
        try:
            baseline = load_baseline(BASELINE_PATH)
        except Exception as exc:
            notes.append(f"Baseline không tải được: {exc}")
    else:
        notes.append("Chưa tìm thấy mô hình Baseline trong models/baseline/tfidf_logreg.joblib.")

    return ModerationEngine(distilbert=distilbert, baseline=baseline, allow_demo_fallback=True), notes


def _serialize_result(res: ModerationResult, author: str = "user", source: str = "manual") -> dict[str, Any]:
    return {
        "author": author,
        "source": source,
        "text": res.text,
        "highlighted_html": highlight_text_html(res.text, res.trigger_terms, res.identity_groups),
        "p_toxic": round(float(res.p_toxic), 4),
        "risk_level": res.risk_level,
        "action": res.action,
        "is_flagged": res.is_flagged,
        "identity_groups": res.identity_groups,
        "bias_watch": res.bias_watch,
        "trigger_terms": res.trigger_terms,
        "distilbert_prob": round(float(res.distilbert_prob), 4) if res.distilbert_prob is not None else None,
        "baseline_prob": round(float(res.baseline_prob), 4) if res.baseline_prob is not None else None,
        "model_used": res.model_used,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }


def _summarize(items: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "total": len(items),
        "safe": sum(1 for i in items if i["risk_level"] == "safe"),
        "review": sum(1 for i in items if i["risk_level"] == "review"),
        "block": sum(1 for i in items if i["risk_level"] == "block"),
        "bias_watch": sum(1 for i in items if i["bias_watch"]),
    }


def create_app(engine: ModerationEngine | None = None, load_notes: list[str] | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(WEB_DIR / "templates"),
        static_folder=str(WEB_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB CSV limit

    if engine is None:
        engine, load_notes = _load_engine()
    notes = load_notes or []

    # In-memory state for live moderation queue & audit history
    queue_items: list[dict[str, Any]] = []
    history_log: list[dict[str, Any]] = []
    stream_cursor = {"idx": 0}

    def _enqueue(items: list[dict[str, Any]]) -> int:
        existing = {(q["text"], q["source"]) for q in queue_items}
        added = 0
        for it in items:
            if not it["is_flagged"]:
                continue
            key = (it["text"], it["source"])
            if key in existing:
                continue
            q = {
                "id": f"q_{int(time.time() * 1000)}_{len(queue_items) + 1}",
                **it,
            }
            queue_items.insert(0, q)
            existing.add(key)
            added += 1
        return added

    def _parse_thresholds(payload: dict[str, Any]) -> tuple[float, float, str]:
        review_thr = float(payload.get("review_threshold", DEFAULT_REVIEW_THRESHOLD))
        block_thr = float(payload.get("block_threshold", DEFAULT_BLOCK_THRESHOLD))
        review_thr = max(0.05, min(0.95, review_thr))
        block_thr = max(0.05, min(0.95, block_thr))
        mode = str(payload.get("mode", "auto"))
        if mode not in ("auto", "compare", "distilbert", "baseline"):
            mode = "auto"
        return review_thr, block_thr, mode

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def api_status():
        return jsonify({
            "available_models": engine.available_models,
            "is_demo_mode": engine.is_demo_mode,
            "notes": notes,
            "default_review_threshold": DEFAULT_REVIEW_THRESHOLD,
            "default_block_threshold": DEFAULT_BLOCK_THRESHOLD,
            "queue_count": len(queue_items),
            "history_count": len(history_log),
            "samples": [
                {"id": key, "title": val["title"], "url": val["url"], "count": len(val["comments"])}
                for key, val in SAMPLE_ARTICLES.items()
            ],
        })

    @app.post("/api/scan-url")
    def api_scan_url():
        payload = request.get_json(silent=True) or {}
        review_thr, block_thr, mode = _parse_thresholds(payload)
        sample_id = payload.get("sample_id")
        max_comments = int(payload.get("max_comments", 25))
        max_comments = max(1, min(100, max_comments))

        if sample_id and sample_id in SAMPLE_ARTICLES:
            s = SAMPLE_ARTICLES[sample_id]
            title = s["title"]
            url = s["url"]
            source_type = "sample"
            note = "Bài viết mẫu offline phục vụ thuyết trình và demo nhanh."
            comments = s["comments"][:max_comments]
        else:
            url_input = str(payload.get("url", "")).strip()
            try:
                fetched = extract_comments_from_url(url_input, max_comments=max_comments)
            except CommentFetchError as exc:
                return jsonify({"error": str(exc)}), 400
            title = fetched.title
            url = fetched.url
            source_type = fetched.source_type
            note = fetched.note
            comments = fetched.comments

        texts = [c.text for c in comments]
        results = engine.predict_batch(texts, mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        source_label = f"URL: {title[:42]}"
        items = [_serialize_result(r, author=c.author, source=source_label) for c, r in zip(comments, results)]
        items.sort(key=lambda x: x["p_toxic"], reverse=True)
        enqueued = _enqueue(items)

        return jsonify({
            "title": title,
            "url": url,
            "source_type": source_type,
            "note": note,
            "summary": _summarize(items),
            "enqueued": enqueued,
            "queue_count": len(queue_items),
            "items": items,
        })

    @app.post("/api/analyze-text")
    def api_analyze_text():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Vui lòng nhập nội dung bình luận."}), 400
        author = str(payload.get("author", "you")).strip() or "you"
        review_thr, block_thr, mode = _parse_thresholds(payload)
        res = engine.predict_batch([text], mode=mode, review_threshold=review_thr, block_threshold=block_thr)[0]
        item = _serialize_result(res, author=author, source="Live Feed")
        enqueued = _enqueue([item])
        return jsonify({
            "item": item,
            "enqueued": enqueued,
            "queue_count": len(queue_items),
        })

    @app.post("/api/stream-batch")
    def api_stream_batch():
        payload = request.get_json(silent=True) or {}
        review_thr, block_thr, mode = _parse_thresholds(payload)
        count = max(1, min(6, int(payload.get("count", 3))))
        start = stream_cursor["idx"] % len(LIVE_STREAM_SAMPLES)
        batch = [LIVE_STREAM_SAMPLES[(start + i) % len(LIVE_STREAM_SAMPLES)] for i in range(count)]
        stream_cursor["idx"] = start + count
        results = engine.predict_batch([t for _, t in batch], mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        items = [_serialize_result(r, author=author, source="Live Feed") for (author, _), r in zip(batch, results)]
        enqueued = _enqueue(items)
        return jsonify({
            "items": items,
            "enqueued": enqueued,
            "queue_count": len(queue_items),
        })

    @app.post("/api/scan-csv")
    def api_scan_csv():
        if "file" not in request.files:
            return jsonify({"error": "Vui lòng chọn file CSV để tải lên."}), 400
        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "Tên file CSV không hợp lệ."}), 400
        review_thr, block_thr, mode = _parse_thresholds(request.form.to_dict())
        max_rows = max(1, min(500, int(request.form.get("max_rows", 100))))

        try:
            raw = file.read().decode("utf-8-sig", errors="replace")
            df = pd.read_csv(io.StringIO(raw))
        except Exception as exc:
            return jsonify({"error": f"Không đọc được file CSV: {exc}"}), 400

        if df.empty:
            return jsonify({"error": "File CSV không có dữ liệu."}), 400

        preferred = [c for c in ("comment_text", "comment", "text", "content", "body", "message") if c in df.columns]
        col = request.form.get("text_col")
        if not col or col not in df.columns:
            col = preferred[0] if preferred else df.columns[0]

        sample_df = df.head(max_rows)
        texts = sample_df[col].fillna("").astype(str).tolist()
        results = engine.predict_batch(texts, mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        source_label = f"CSV: {file.filename[:32]}"
        items = [_serialize_result(r, author=f"row_{i + 1}", source=source_label) for i, r in enumerate(results)]
        items.sort(key=lambda x: x["p_toxic"], reverse=True)
        enqueued = _enqueue(items)
        return jsonify({
            "filename": file.filename,
            "text_column": col,
            "columns": list(df.columns),
            "summary": _summarize(items),
            "enqueued": enqueued,
            "queue_count": len(queue_items),
            "items": items,
        })

    @app.get("/api/queue")
    def api_queue():
        return jsonify({"queue": queue_items, "history": history_log})

    @app.post("/api/queue/<item_id>/decide")
    def api_queue_decide(item_id: str):
        payload = request.get_json(silent=True) or {}
        decision = str(payload.get("decision", "")).strip()
        if decision not in ("approve", "remove"):
            return jsonify({"error": "Quyết định không hợp lệ."}), 400
        for idx, q in enumerate(queue_items):
            if q["id"] == item_id:
                removed = queue_items.pop(idx)
                label = "Approved (False Positive)" if decision == "approve" else "Removed (Confirmed Toxic)"
                history_log.insert(0, {
                    **removed,
                    "decision": label,
                    "decision_code": decision,
                    "decided_at": datetime.now().strftime("%H:%M:%S"),
                })
                return jsonify({"ok": True, "queue": queue_items, "history": history_log})
        return jsonify({"error": "Không tìm thấy mục trong hàng đợi."}), 404

    @app.get("/api/evaluation")
    def api_evaluation():
        metrics_path = RESULTS_DIR / "metrics.json"
        bias_path = RESULTS_DIR / "bias_analysis.csv"
        err_path = RESULTS_DIR / "error_summary.json"
        fig_dir = RESULTS_DIR / "figures"

        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            is_live_results = True
        else:
            metrics = README_FALLBACK_METRICS
            is_live_results = False

        if bias_path.exists():
            bdf = pd.read_csv(bias_path)
            bias_rows: list[dict[str, Any]] = []
            for group, grp_df in bdf.groupby("group", sort=False):
                row: dict[str, Any] = {"group": group}
                for _, r in grp_df.iterrows():
                    row[str(r["model"])] = round(float(r["false_positive_rate"]) * 100, 2)
                    row["n_nontoxic"] = int(r["n_nontoxic"])
                bias_rows.append(row)
        else:
            bias_rows = README_FALLBACK_BIAS

        error_summary = json.loads(err_path.read_text(encoding="utf-8")) if err_path.exists() else None
        figures = []
        for fname in ("confusion_matrix_baseline.png", "confusion_matrix_distilbert.png", "roc_curves.png"):
            if (fig_dir / fname).exists():
                figures.append({"name": fname, "url": f"/results/figures/{fname}"})

        return jsonify({
            "is_live_results": is_live_results,
            "metrics": metrics,
            "bias": bias_rows,
            "error_summary": error_summary,
            "figures": figures,
        })

    @app.get("/results/figures/<path:filename>")
    def serve_figure(filename: str):
        return send_from_directory(str(RESULTS_DIR / "figures"), filename)

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"AI Content Moderation Hub running at http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
