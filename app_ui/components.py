"""Reusable HTML rendering helpers for the Streamlit moderation dashboard."""
from __future__ import annotations

import html

from src.moderation import RISK_META, ModerationResult, highlight_text_html


def render_hero_banner(active_model_label: str, is_demo: bool) -> str:
    mode_pill = "Demo Heuristic Mode" if is_demo else f"Model: {active_model_label}"
    return f"""
    <div class="hero-banner">
        <div class="hero-title">🛡️ AI Content Moderation Hub</div>
        <p class="hero-sub">
            Hệ thống kiểm duyệt bình luận độc hại <strong>chủ động</strong> — tự động quét từ
            <strong>link bài viết</strong>, luồng bình luận trực tiếp và file CSV, kết hợp cảnh báo
            <strong>thiên kiến định danh (Bias Watch)</strong> và hàng đợi <strong>Human-in-the-Loop</strong>.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">DS467A · Team 37</span>
            <span class="hero-pill">Jigsaw Dataset · DistilBERT vs TF-IDF+LR</span>
            <span class="hero-pill">{html.escape(mode_pill)}</span>
            <span class="hero-pill">3-Tier Auto Policy</span>
        </div>
    </div>
    """


def render_kpi_card(label: str, value: str, sub: str = "", variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    return f"""
    <div class="{cls}">
        <div class="kpi-label">{html.escape(label)}</div>
        <div class="kpi-value">{html.escape(value)}</div>
        {sub_html}
    </div>
    """


def render_comment_card(
    res: ModerationResult,
    author: str = "User",
    source_meta: str = "",
    blur_blocked: bool = False,
) -> str:
    meta = RISK_META[res.risk_level]
    pct = max(0.0, min(100.0, res.p_toxic * 100.0))
    badge_cls = f"badge badge-{res.risk_level}"
    fill_cls = f"prob-fill-{res.risk_level}"

    bias_html = ""
    if res.bias_watch:
        grp_str = html.escape(", ".join(res.identity_groups))
        bias_html = f'<span class="badge badge-bias" title="Nhóm: {grp_str}">⚠️ Bias Watch ({grp_str})</span>'

    compare_html = ""
    if res.distilbert_prob is not None and res.baseline_prob is not None:
        compare_html = (
            f'<span class="badge badge-model">'
            f'DistilBERT: {res.distilbert_prob:.2f} · Baseline: {res.baseline_prob:.2f}'
            f'</span>'
        )
    else:
        compare_html = f'<span class="badge badge-model">{html.escape(res.model_used)}</span>'

    triggers_html = ""
    if res.trigger_terms:
        joined = ", ".join(html.escape(t) for t in res.trigger_terms)
        triggers_html = f'<span>🔎 Từ khóa nghi ngờ: <strong>{joined}</strong></span>'

    body_html = highlight_text_html(res.text, res.trigger_terms, res.identity_groups)
    body_cls = "mod-body blurred" if (blur_blocked and res.risk_level == "block") else "mod-body"
    meta_html = f'<span class="mod-meta">{html.escape(source_meta)}</span>' if source_meta else ""

    return f"""
    <div class="mod-card risk-{res.risk_level}">
        <div class="mod-header">
            <div>
                <span class="mod-author">@{html.escape(author)}</span>
                {meta_html}
            </div>
            <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">
                <span class="{badge_cls}">{meta['icon']} {meta['label']} · {pct:.1f}%</span>
                {bias_html}
                {compare_html}
            </div>
        </div>
        <div class="prob-track"><div class="{fill_cls}" style="width:{pct:.1f}%"></div></div>
        <div class="{body_cls}">{body_html}</div>
        <div class="mod-footer">
            <span>⚡ <strong>Hành động:</strong> {html.escape(res.action)}</span>
            {triggers_html}
        </div>
    </div>
    """
