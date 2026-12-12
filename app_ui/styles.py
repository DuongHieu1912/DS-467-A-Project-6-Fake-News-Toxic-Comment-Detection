"""Custom CSS theme for a clean, modern AI Content Moderation dashboard."""

CUSTOM_CSS = """
<style>
/* ---- Global Layout ---- */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* ---- Hero Banner ---- */
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 52%, #1d4ed8 100%);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 18px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    color: #f8fafc;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    color: #ffffff;
}
.hero-sub {
    font-size: 0.96rem;
    color: #cbd5e1;
    margin: 0;
    line-height: 1.5;
}
.hero-pills {
    margin-top: 0.85rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.hero-pill {
    display: inline-block;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #f1f5f9;
}

/* ---- KPI Cards ---- */
.kpi-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(248,250,252,0.96) 100%);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.6rem;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.2rem;
}
.kpi-safe .kpi-value { color: #059669; }
.kpi-review .kpi-value { color: #d97706; }
.kpi-block .kpi-value { color: #dc2626; }
.kpi-bias .kpi-value { color: #7c3aed; }

/* ---- Comment Cards ---- */
.mod-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #94a3b8;
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
}
.mod-card.risk-safe   { border-left-color: #10b981; }
.mod-card.risk-review { border-left-color: #f59e0b; background: #fffbeb; }
.mod-card.risk-block  { border-left-color: #ef4444; background: #fef2f2; }

.mod-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.45rem;
}
.mod-author {
    font-weight: 700;
    color: #0f172a;
    font-size: 0.9rem;
}
.mod-meta {
    font-size: 0.78rem;
    color: #64748b;
    margin-left: 0.4rem;
}
.mod-body {
    font-size: 0.95rem;
    color: #1e293b;
    line-height: 1.55;
    margin-bottom: 0.55rem;
}
.mod-body.blurred {
    filter: blur(4px);
    user-select: none;
    transition: filter 0.2s ease;
}
.mod-body.blurred:hover {
    filter: blur(0px);
}
.mod-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.8rem;
    color: #475569;
}

/* ---- Badges ---- */
.badge {
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.badge-safe   { background: #d1fae5; color: #065f46; }
.badge-review { background: #fef3c7; color: #92400e; }
.badge-block  { background: #fee2e2; color: #991b1b; }
.badge-bias   { background: #ede9fe; color: #5b21b6; border: 1px solid #c4b5fd; }
.badge-model  { background: #e0f2fe; color: #075985; }

/* ---- Token Highlights ---- */
.tok-toxic {
    background: #fecaca;
    color: #7f1d1d;
    padding: 0.05rem 0.28rem;
    border-radius: 5px;
    font-weight: 700;
    border-bottom: 2px solid #dc2626;
}
.tok-identity {
    background: #ede9fe;
    color: #4c1d95;
    padding: 0.05rem 0.28rem;
    border-radius: 5px;
    font-weight: 600;
    border-bottom: 2px solid #7c3aed;
}

/* ---- Probability Bar ---- */
.prob-track {
    width: 100%;
    height: 7px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin: 0.35rem 0 0.45rem 0;
}
.prob-fill-safe   { height: 100%; background: linear-gradient(90deg, #10b981, #34d399); border-radius: 999px; }
.prob-fill-review { height: 100%; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 999px; }
.prob-fill-block  { height: 100%; background: linear-gradient(90deg, #dc2626, #f87171); border-radius: 999px; }

/* ---- Section Headings ---- */
.section-kicker {
    font-size: 0.78rem;
    font-weight: 700;
    color: #2563eb;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.15rem;
}

/* ---- Dark Mode Adjustments ---- */
@media (prefers-color-scheme: dark) {
    .kpi-card, .mod-card {
        background: #1e293b;
        border-color: #334155;
    }
    .kpi-value, .mod-author, .mod-body {
        color: #f1f5f9;
    }
    .kpi-label, .kpi-sub, .mod-meta, .mod-footer {
        color: #94a3b8;
    }
    .mod-card.risk-review { background: rgba(245, 158, 11, 0.10); }
    .mod-card.risk-block  { background: rgba(239, 68, 68, 0.11); }
    .prob-track { background: #334155; }
}
</style>
"""
