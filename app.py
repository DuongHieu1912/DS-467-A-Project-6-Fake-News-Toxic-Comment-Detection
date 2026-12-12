"""Proactive AI Content Moderation Dashboard.  Run:  streamlit run app.py

Features:
  * Proactive URL Comment Scanner (Hacker News, Reddit, Wikipedia Talk, generic HTML + offline samples)
  * Live Comment Feed with 3-tier auto-moderation policy (Safe / Needs Review / High Risk)
  * Batch CSV Scanner with risk summary and CSV export
  * Human-in-the-Loop Moderator Queue & Moderation History
  * Dynamic Evaluation & Identity-Bias Dashboard reading from results/
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from app_ui.components import render_comment_card, render_hero_banner, render_kpi_card
from app_ui.styles import CUSTOM_CSS
from src.comment_fetcher import (
    SAMPLE_ARTICLES,
    CommentFetchError,
    FetchResult,
    extract_comments_from_url,
)
from src.config import BASELINE_PATH, DISTILBERT_DIR, RESULTS_DIR
from src.inference import DistilBertClassifier, ModelNotFoundError, model_dir_ready
from src.moderation import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    ModerationEngine,
    ModerationResult,
)
from src.train_baseline import load_baseline

st.set_page_config(
    page_title="AI Content Moderation Hub | Team 37",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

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


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_engine() -> tuple[ModerationEngine, list[str]]:
    """Load available trained models without crashing if one or both are absent."""
    notes: list[str] = []
    distilbert = None
    baseline = None

    if model_dir_ready(DISTILBERT_DIR):
        try:
            distilbert = DistilBertClassifier(DISTILBERT_DIR)
        except (ModelNotFoundError, RuntimeError, Exception) as exc:
            notes.append(f"DistilBERT không tải được: {exc}")
    else:
        notes.append("Chưa tìm thấy checkpoint DistilBERT (`python -m src.train_distilbert`).")

    if Path(BASELINE_PATH).exists():
        try:
            baseline = load_baseline(BASELINE_PATH)
        except Exception as exc:
            notes.append(f"Baseline không tải được: {exc}")
    else:
        notes.append("Chưa tìm thấy mô hình Baseline (`python -m src.train_baseline`).")

    return ModerationEngine(distilbert=distilbert, baseline=baseline, allow_demo_fallback=True), notes


def _init_state() -> None:
    defaults = {
        "feed_items": [],  # list[dict]
        "queue_items": [],  # list[dict]
        "history_log": [],  # list[dict]
        "last_url_scan": None,  # dict | None
        "stream_cursor": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _enqueue_flagged(items: list[dict], source_label: str) -> int:
    existing_keys = {(q["text"], q["source"]) for q in st.session_state["queue_items"]}
    added = 0
    for item in items:
        res: ModerationResult = item["result"]
        if not res.is_flagged:
            continue
        key = (res.text, source_label)
        if key in existing_keys:
            continue
        st.session_state["queue_items"].append(
            {
                "id": f"q_{len(st.session_state['queue_items']) + 1}_{int(time.time() * 1000) % 100000}",
                "author": item.get("author", "User"),
                "source": source_label,
                "text": res.text,
                "p_toxic": res.p_toxic,
                "risk_level": res.risk_level,
                "bias_watch": res.bias_watch,
                "identity_groups": res.identity_groups,
                "trigger_terms": res.trigger_terms,
                "time": datetime.now().strftime("%H:%M:%S"),
            }
        )
        existing_keys.add(key)
        added += 1
    return added


def _render_kpi_row(results: list[ModerationResult]) -> None:
    total = len(results)
    n_safe = sum(1 for r in results if r.risk_level == "safe")
    n_review = sum(1 for r in results if r.risk_level == "review")
    n_block = sum(1 for r in results if r.risk_level == "block")
    n_bias = sum(1 for r in results if r.bias_watch)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(render_kpi_card("Tổng bình luận", f"{total}", "Đã quét tự động"), unsafe_allow_html=True)
    c2.markdown(
        render_kpi_card("An toàn", f"{n_safe}", f"{(n_safe / total * 100) if total else 0:.0f}% hiển thị", "kpi-safe"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card("Cần kiểm duyệt", f"{n_review}", "Tạm ẩn / Queue", "kpi-review"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_kpi_card("Độc hại cao", f"{n_block}", "Tự động ẩn & cảnh báo", "kpi-block"),
        unsafe_allow_html=True,
    )
    c5.markdown(
        render_kpi_card("Bias Watch", f"{n_bias}", "Chứa từ định danh", "kpi-bias"),
        unsafe_allow_html=True,
    )


def _results_to_dataframe(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        r: ModerationResult = it["result"]
        rows.append(
            {
                "author": it.get("author", "User"),
                "comment_text": r.text,
                "p_toxic": round(r.p_toxic, 4),
                "risk_level": r.risk_level,
                "action": r.action,
                "bias_watch": r.bias_watch,
                "identity_groups": ", ".join(r.identity_groups),
                "trigger_terms": ", ".join(r.trigger_terms),
                "distilbert_prob": round(r.distilbert_prob, 4) if r.distilbert_prob is not None else None,
                "baseline_prob": round(r.baseline_prob, 4) if r.baseline_prob is not None else None,
                "model_used": r.model_used,
            }
        )
    return pd.DataFrame(rows)


def _build_sidebar(engine: ModerationEngine, load_notes: list[str]) -> tuple[str, float, float, bool]:
    with st.sidebar:
        st.markdown("## ⚙️ Cấu hình kiểm duyệt")
        if engine.is_demo_mode:
            st.warning(
                "**Đang chạy chế độ Demo Heuristic** (chưa có checkpoint đã huấn luyện trong `models/`). "
                "Giao diện & luồng kiểm duyệt hoạt động đầy đủ; để dùng điểm số DistilBERT thực tế, "
                "hãy huấn luyện hoặc chép thư mục `models/` vào repo."
            )
            for note in load_notes:
                st.caption(f"• {note}")
        else:
            st.success(f"Đã tải mô hình: **{', '.join(engine.available_models)}**")

        mode_options = []
        if engine.distilbert is not None and engine.baseline is not None:
            mode_options = [("compare", "So sánh DistilBERT + Baseline"), ("distilbert", "Chỉ DistilBERT"), ("baseline", "Chỉ Baseline")]
        elif engine.distilbert is not None:
            mode_options = [("distilbert", "DistilBERT")]
        elif engine.baseline is not None:
            mode_options = [("baseline", "TF-IDF + Logistic Regression")]
        else:
            mode_options = [("auto", "Demo Heuristic (chưa có model)")]

        mode = st.selectbox(
            "Chế độ chấm điểm",
            options=[o[0] for o in mode_options],
            format_func=lambda k: dict(mode_options)[k],
        )

        st.markdown("### 🎚️ Chính sách 3 mức rủi ro")
        review_thr = st.slider(
            "Ngưỡng 🟡 Cần kiểm duyệt",
            min_value=0.10,
            max_value=0.80,
            value=DEFAULT_REVIEW_THRESHOLD,
            step=0.05,
            help="Từ ngưỡng này trở lên, bình luận bị tạm ẩn và đưa vào hàng đợi kiểm duyệt.",
        )
        block_thr = st.slider(
            "Ngưỡng 🔴 Tự động ẩn",
            min_value=0.20,
            max_value=0.95,
            value=DEFAULT_BLOCK_THRESHOLD,
            step=0.05,
            help="Từ ngưỡng này trở lên, bình luận bị coi là độc hại cao và tự động ẩn ngay.",
        )
        if review_thr > block_thr:
            st.caption("⚠️ Ngưỡng duyệt > ngưỡng ẩn — hệ thống sẽ tự hoán đổi để giữ đúng thứ tự.")

        blur_blocked = st.checkbox("Làm mờ nội dung độc hại cao (di chuột để xem)", value=False)

        st.divider()
        q_len = len(st.session_state["queue_items"])
        st.metric("📋 Hàng đợi cần duyệt", q_len)
        st.caption(
            "💡 **Nguyên tắc Responsible AI:** dự đoán AI là công cụ hỗ trợ, "
            "không thay thế phán quyết cuối cùng của người kiểm duyệt."
        )

    return mode, review_thr, block_thr, blur_blocked


def _tab_url_scanner(engine: ModerationEngine, mode: str, review_thr: float, block_thr: float, blur_blocked: bool) -> None:
    st.markdown('<div class="section-kicker">Kiểm duyệt chủ động</div>', unsafe_allow_html=True)
    st.subheader("🌐 Quét bình luận tự động từ link bài viết")
    st.caption(
        "Hỗ trợ tốt nhất: **Hacker News** (`news.ycombinator.com/item?id=...`), "
        "**Wikipedia Talk** (`en.wikipedia.org/wiki/Talk:...`), **Reddit công khai**, "
        "và các trang HTML tĩnh. Nếu trang bật chống bot/CAPTCHA hoặc tải bình luận bằng JS, "
        "hệ thống sẽ thông báo rõ để bạn chuyển sang CSV hoặc dán text."
    )

    with st.form("url_scan_form", clear_on_submit=False):
        c_url, c_max, c_btn = st.columns([5, 1.4, 1.4])
        url_input = c_url.text_input(
            "Đường dẫn bài viết",
            placeholder="https://news.ycombinator.com/item?id=...",
            label_visibility="collapsed",
        )
        max_comments = c_max.number_input("Số mẫu tối đa", min_value=5, max_value=100, value=25, step=5, label_visibility="collapsed")
        scan_clicked = c_btn.form_submit_button("🔍 Quét ngay", type="primary", use_container_width=True)

    st.caption("Hoặc chọn nhanh một **bài viết mẫu (chạy cả khi không có mạng)** để demo:")
    sample_cols = st.columns(len(SAMPLE_ARTICLES))
    chosen_sample: str | None = None
    for col, name in zip(sample_cols, SAMPLE_ARTICLES.keys()):
        if col.button(f"📰 {name}", use_container_width=True, key=f"sample_{name}"):
            chosen_sample = name

    fetched: FetchResult | None = None
    if scan_clicked:
        with st.spinner("Đang tải và trích xuất bình luận từ đường dẫn..."):
            try:
                fetched = extract_comments_from_url(url_input, max_comments=int(max_comments))
            except CommentFetchError as exc:
                st.error(f"Không thể quét URL: {exc}")
    elif chosen_sample is not None:
        s = SAMPLE_ARTICLES[chosen_sample]
        fetched = FetchResult(
            url=s["url"],
            title=s["title"],
            source_type="sample",
            comments=s["comments"],
            note="Dữ liệu mẫu offline phục vụ thuyết trình và demo nhanh.",
        )

    if fetched is not None:
        texts = [c.text for c in fetched.comments]
        results = engine.predict_batch(texts, mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        items = [
            {"author": c.author, "result": r}
            for c, r in zip(fetched.comments, results)
        ]
        # Sort highest risk first so moderators immediately see critical comments.
        items.sort(key=lambda x: x["result"].p_toxic, reverse=True)
        added = _enqueue_flagged(items, source_label=f"URL: {fetched.title[:40]}")
        st.session_state["last_url_scan"] = {
            "title": fetched.title,
            "url": fetched.url,
            "source_type": fetched.source_type,
            "note": fetched.note,
            "items": items,
            "enqueued": added,
        }

    scan = st.session_state.get("last_url_scan")
    if not scan:
        st.info("Nhập link bài viết ở trên hoặc bấm một nút **bài viết mẫu** để bắt đầu quét chủ động.")
        return

    st.markdown(f"#### 📄 {scan['title']}")
    st.caption(f"Nguồn: `{scan['source_type']}` · {scan['url']} — {scan['note']}")
    if scan["enqueued"] > 0:
        st.toast(f"Đã tự động chuyển {scan['enqueued']} bình luận nghi ngờ vào Hàng đợi kiểm duyệt!", icon="📋")

    items = scan["items"]
    results = [x["result"] for x in items]
    _render_kpi_row(results)

    f_col, dl_col = st.columns([3, 1])
    risk_filter = f_col.multiselect(
        "Lọc theo mức rủi ro",
        options=["block", "review", "safe"],
        default=["block", "review", "safe"],
        format_func=lambda k: {"block": "🔴 Độc hại cao", "review": "🟡 Cần kiểm duyệt", "safe": "🟢 An toàn"}[k],
    )
    export_df = _results_to_dataframe(items)
    dl_col.download_button(
        "⬇️ Xuất báo cáo CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="url_moderation_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

    visible = [it for it in items if it["result"].risk_level in risk_filter]
    if not visible:
        st.info("Không có bình luận nào khớp bộ lọc.")
    for it in visible:
        st.markdown(
            render_comment_card(it["result"], author=it["author"], source_meta=scan["source_type"], blur_blocked=blur_blocked),
            unsafe_allow_html=True,
        )


def _tab_live_feed(engine: ModerationEngine, mode: str, review_thr: float, block_thr: float, blur_blocked: bool) -> None:
    st.markdown('<div class="section-kicker">Mô phỏng mạng xã hội</div>', unsafe_allow_html=True)
    st.subheader("💬 Live Comment Feed — Tự động phát hiện ngay khi xuất hiện")

    st.markdown(
        """
        <div class="mod-card risk-safe" style="border-left-color:#2563eb;">
            <div class="mod-author">📢 Bài đăng giả lập · Community Discussion</div>
            <div class="mod-body" style="margin-bottom:0;">
                <em>"Should platforms automatically hide toxic comments, or keep human moderators in the loop?"</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_post, c_stream, c_clear = st.columns([5, 2, 1.3])
    with c_post:
        with st.form("live_comment_form", clear_on_submit=True):
            fc1, fc2 = st.columns([4, 1.4])
            new_text = fc1.text_input(
                "Viết bình luận tiếng Anh",
                placeholder="Type a comment to test real-time auto-moderation...",
                label_visibility="collapsed",
            )
            submit = fc2.form_submit_button("Gửi bình luận", type="primary", use_container_width=True)
    with c_stream:
        stream_next = st.button("▶️ Đổ thêm bình luận mẫu", use_container_width=True)
    with c_clear:
        if st.button("🗑️ Xóa feed", use_container_width=True):
            st.session_state["feed_items"] = []
            st.session_state["stream_cursor"] = 0
            st.rerun()

    if submit and new_text.strip():
        res = engine.predict_batch([new_text.strip()], mode=mode, review_threshold=review_thr, block_threshold=block_thr)[0]
        entry = {"author": "you", "time": datetime.now().strftime("%H:%M:%S"), "result": res}
        st.session_state["feed_items"].insert(0, entry)
        if res.is_flagged:
            _enqueue_flagged([entry], source_label="Live Feed")
        if res.risk_level == "block":
            st.error("🚫 **Cảnh báo trước khi hiển thị:** Bình luận có khả năng độc hại cao và đã bị hệ thống tự động ẩn. Bạn có muốn chỉnh sửa ngôn từ không?")
        elif res.risk_level == "review":
            st.warning("⏳ Bình luận được gắn cờ **Cần kiểm duyệt** và đã tự động chuyển vào Hàng đợi cho người quản trị.")
        else:
            st.success("✅ Bình luận an toàn và đã được hiển thị ngay.")

    if stream_next:
        idx = st.session_state["stream_cursor"] % len(LIVE_STREAM_SAMPLES)
        batch = [LIVE_STREAM_SAMPLES[(idx + i) % len(LIVE_STREAM_SAMPLES)] for i in range(3)]
        st.session_state["stream_cursor"] = idx + 3
        results = engine.predict_batch([t for _, t in batch], mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        new_entries = [
            {"author": author, "time": datetime.now().strftime("%H:%M:%S"), "result": r}
            for (author, _), r in zip(batch, results)
        ]
        st.session_state["feed_items"] = list(reversed(new_entries)) + st.session_state["feed_items"]
        added = _enqueue_flagged(new_entries, source_label="Live Feed")
        if added:
            st.toast(f"Phát hiện & chuyển {added} bình luận nghi ngờ vào Hàng đợi!", icon="🛡️")

    feed = st.session_state["feed_items"]
    if not feed:
        st.info("Bấm **▶️ Đổ thêm bình luận mẫu** hoặc gửi một bình luận mới để xem hệ thống tự động phân loại.")
        return

    _render_kpi_row([x["result"] for x in feed])
    for item in feed:
        st.markdown(
            render_comment_card(item["result"], author=item["author"], source_meta=item["time"], blur_blocked=blur_blocked),
            unsafe_allow_html=True,
        )


def _tab_batch_csv(engine: ModerationEngine, mode: str, review_thr: float, block_thr: float) -> None:
    st.markdown('<div class="section-kicker">Phân tích dữ liệu lớn</div>', unsafe_allow_html=True)
    st.subheader("📂 Quét bình luận hàng loạt từ file CSV")

    uploaded = st.file_uploader("Tải lên file CSV chứa cột văn bản (ví dụ: `comment_text`, `comment`, `text`)", type=["csv"])
    if uploaded is None:
        st.info("Chưa có file nào được tải lên. Bạn có thể dùng thử file `data/processed/test.csv` sau khi chạy pipeline.")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Không đọc được file CSV: {exc}")
        return

    preferred = [c for c in ("comment_text", "comment", "text", "content", "body", "message") if c in df.columns]
    default_col = preferred[0] if preferred else df.columns[0]
    c1, c2 = st.columns([2, 1])
    text_col = c1.selectbox("Chọn cột chứa nội dung bình luận", options=list(df.columns), index=list(df.columns).index(default_col))
    max_rows = c2.number_input("Số dòng quét tối đa", min_value=1, max_value=min(500, max(1, len(df))), value=min(100, len(df)))

    if st.button("🚀 Bắt đầu quét CSV", type="primary"):
        sample_df = df.head(int(max_rows)).copy()
        texts = sample_df[text_col].fillna("").astype(str).tolist()
        with st.spinner(f"Đang quét {len(texts)} bình luận..."):
            results = engine.predict_batch(texts, mode=mode, review_threshold=review_thr, block_threshold=block_thr)
        items = [{"author": f"row_{i+1}", "result": r} for i, r in enumerate(results)]
        added = _enqueue_flagged(items, source_label=f"CSV: {uploaded.name[:30]}")
        _render_kpi_row(results)

        counts = pd.Series([r.risk_level for r in results]).value_counts().reindex(["safe", "review", "block"], fill_value=0)
        st.bar_chart(counts.rename(index={"safe": "An toàn", "review": "Cần duyệt", "block": "Độc hại cao"}))

        out_df = _results_to_dataframe(items).sort_values("p_toxic", ascending=False)
        st.dataframe(out_df, use_container_width=True, height=340)
        st.download_button(
            "⬇️ Tải kết quả CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_moderation_results.csv",
            mime="text/csv",
        )
        if added:
            st.success(f"Đã thêm {added} bình luận bị gắn cờ vào Hàng đợi kiểm duyệt.")


def _tab_queue() -> None:
    st.markdown('<div class="section-kicker">Human-in-the-Loop</div>', unsafe_allow_html=True)
    st.subheader("📋 Hàng đợi kiểm duyệt & Lịch sử xử lý")

    queue = st.session_state["queue_items"]
    if not queue:
        st.success("🎉 Hàng đợi hiện đang trống! Mọi bình luận bị gắn cờ từ URL / Live Feed / CSV sẽ tự động xuất hiện ở đây.")
    else:
        st.caption(f"Có **{len(queue)}** bình luận đang chờ quyết định từ người kiểm duyệt.")
        for idx, q in enumerate(list(queue)):
            res = ModerationResult(
                text=q["text"],
                p_toxic=q["p_toxic"],
                risk_level=q["risk_level"],
                action="Chờ người kiểm duyệt quyết định",
                identity_groups=q.get("identity_groups", []),
                bias_watch=q.get("bias_watch", False),
                trigger_terms=q.get("trigger_terms", []),
                model_used=q.get("source", "queue"),
            )
            st.markdown(render_comment_card(res, author=q["author"], source_meta=f"{q['source']} · {q['time']}"), unsafe_allow_html=True)
            b1, b2, _ = st.columns([1.4, 1.4, 4])
            if b1.button("✅ Duyệt (Báo nhầm)", key=f"approve_{q['id']}", use_container_width=True):
                st.session_state["history_log"].insert(0, {**q, "decision": "Approved (False Positive)", "decided_at": datetime.now().strftime("%H:%M:%S")})
                st.session_state["queue_items"].pop(idx)
                st.rerun()
            if b2.button("🗑️ Xóa vĩnh viễn", key=f"remove_{q['id']}", use_container_width=True):
                st.session_state["history_log"].insert(0, {**q, "decision": "Removed (Confirmed Toxic)", "decided_at": datetime.now().strftime("%H:%M:%S")})
                st.session_state["queue_items"].pop(idx)
                st.rerun()

    st.divider()
    st.markdown("#### 🕘 Lịch sử quyết định kiểm duyệt")
    history = st.session_state["history_log"]
    if not history:
        st.caption("Chưa có quyết định nào trong phiên làm việc này.")
    else:
        hist_df = pd.DataFrame(
            [
                {
                    "Thời gian": h["decided_at"],
                    "Nguồn": h["source"],
                    "Tác giả": h["author"],
                    "P(toxic)": round(h["p_toxic"], 3),
                    "Bias Watch": h["bias_watch"],
                    "Quyết định": h["decision"],
                    "Nội dung": h["text"][:100],
                }
                for h in history
            ]
        )
        st.dataframe(hist_df, use_container_width=True, height=240)


def _tab_evaluation() -> None:
    st.markdown('<div class="section-kicker">Kết quả thực nghiệm</div>', unsafe_allow_html=True)
    st.subheader("📊 So sánh mô hình & Phân tích thiên kiến định danh")

    metrics_path = RESULTS_DIR / "metrics.json"
    bias_path = RESULTS_DIR / "bias_analysis.csv"
    err_path = RESULTS_DIR / "error_summary.json"
    fig_dir = RESULTS_DIR / "figures"

    if not metrics_path.exists():
        st.info(
            "Chưa tìm thấy `results/metrics.json` trong thư mục hiện tại. "
            "Chạy `python -m src.evaluate` để sinh đầy đủ bảng số liệu, biểu đồ và phân tích lỗi động."
        )
        st.markdown("#### Tóm tắt kết quả đã ghi nhận trong `README.md`")
        fallback_df = pd.DataFrame(
            [
                {"Model": "TF-IDF + LogReg", "Macro-F1": 0.8723, "ROC-AUC": 0.9674, "Toxic F1": 0.7718, "FN": 469, "FP": 693},
                {"Model": "DistilBERT (weighted CE)", "Macro-F1": 0.9074, "ROC-AUC": 0.9852, "Toxic F1": 0.8347, "FN": 293, "FP": 555},
            ]
        )
        st.dataframe(fallback_df, use_container_width=True, hide_index=True)
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if "distilbert" in metrics:
        d = metrics["distilbert"]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(render_kpi_card("DistilBERT Macro-F1", f"{d['macro_f1']:.4f}", "Metric chính"), unsafe_allow_html=True)
        c2.markdown(render_kpi_card("DistilBERT ROC-AUC", f"{d['roc_auc']:.4f}", "Khả năng phân tách"), unsafe_allow_html=True)
        c3.markdown(render_kpi_card("Bỏ sót (FN)", f"{d['fn']:,}", "Toxic đoán nhầm Safe", "kpi-review"), unsafe_allow_html=True)
        c4.markdown(render_kpi_card("Báo nhầm (FP)", f"{d['fp']:,}", "Safe đoán nhầm Toxic", "kpi-block"), unsafe_allow_html=True)

    st.dataframe(pd.DataFrame(metrics).T.rename_axis("model").reset_index(), use_container_width=True)

    cm_cols = st.columns(3)
    for col, fname, caption in [
        (cm_cols[0], "confusion_matrix_baseline.png", "Confusion Matrix — Baseline"),
        (cm_cols[1], "confusion_matrix_distilbert.png", "Confusion Matrix — DistilBERT"),
        (cm_cols[2], "roc_curves.png", "ROC Curves (Test Set)"),
    ]:
        p = fig_dir / fname
        if p.exists():
            col.image(str(p), caption=caption, use_container_width=True)

    if bias_path.exists():
        st.markdown("#### ⚖️ Phân tích thiên kiến định danh (False Positive Rate trên mẫu Non-toxic)")
        bias_df = pd.read_csv(bias_path)
        pivot = bias_df.pivot(index="group", columns="model", values="false_positive_rate") * 100
        st.bar_chart(pivot)
        st.dataframe(bias_df, use_container_width=True, height=280)

    if err_path.exists():
        with st.expander("🔍 Chi tiết tóm tắt lỗi (error_summary.json)"):
            st.json(json.loads(err_path.read_text(encoding="utf-8")))


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()

    engine, load_notes = load_engine()
    mode, review_thr, block_thr, blur_blocked = _build_sidebar(engine, load_notes)

    active_label = " + ".join(engine.available_models)
    st.markdown(render_hero_banner(active_label, engine.is_demo_mode), unsafe_allow_html=True)

    tab_url, tab_live, tab_csv, tab_queue, tab_eval = st.tabs([
        "🌐 Quét Link Bài Viết",
        "💬 Live Feed Chủ Động",
        "📂 Quét Hàng Loạt (CSV)",
        f"📋 Hàng Đợi ({len(st.session_state['queue_items'])})",
        "📊 Đánh Giá & Thiên Kiến",
    ])

    with tab_url:
        _tab_url_scanner(engine, mode, review_thr, block_thr, blur_blocked)
    with tab_live:
        _tab_live_feed(engine, mode, review_thr, block_thr, blur_blocked)
    with tab_csv:
        _tab_batch_csv(engine, mode, review_thr, block_thr)
    with tab_queue:
        _tab_queue()
    with tab_eval:
        _tab_evaluation()


main()
