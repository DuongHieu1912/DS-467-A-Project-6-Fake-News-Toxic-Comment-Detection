"""Generate a professionally formatted 15-17 page English academic Word report
for DS467A Project 6 (Team 37) grounded in actual repository code and results.

Usage:
    python make_english_report.py
Output:
    Project_Report_DS467A_Team37_EN.docx
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
TEMP_DIR = ROOT / "_tmp_en_report_assets"
OUT_PATH = ROOT / "Project_Report_DS467A_Team37_EN.docx"

NAVY = "1B365D"
SLATE = "475569"
LIGHT_BG = "F1F5F9"
ALT_ROW = "F8FAFC"
ACCENT = "2563EB"


# ---------------------------------------------------------------------------
# 1. Load live metrics from results/ (with recorded README DistilBERT metrics)
# ---------------------------------------------------------------------------
def load_report_data() -> dict:
    # Recorded full-run DistilBERT metrics from README.md
    distilbert_recorded = {
        "macro_f1": 0.9074, "roc_auc": 0.9852, "accuracy": 0.9646,
        "toxic_precision": 0.7941, "toxic_recall": 0.8796, "toxic_f1": 0.8347,
        "tn": 20947, "fp": 555, "fn": 293, "tp": 2141, "n": 23936,
    }
    baseline_recorded = {
        "macro_f1": 0.8723, "roc_auc": 0.9674, "accuracy": 0.9515,
        "toxic_precision": 0.7393, "toxic_recall": 0.8073, "toxic_f1": 0.7718,
        "tn": 20809, "fp": 693, "fn": 469, "tp": 1965, "n": 23936,
    }
    metrics_path = RESULTS_DIR / "metrics.json"
    if metrics_path.exists():
        live = json.loads(metrics_path.read_text(encoding="utf-8"))
        baseline = live.get("baseline", baseline_recorded)
        distilbert = live.get("distilbert", distilbert_recorded)
    else:
        baseline, distilbert = baseline_recorded, distilbert_recorded

    bias_rows = [
        ("ALL (reference)", 21502, 3.22, 2.58),
        ("gay/lesbian/bisexual", 63, 26.98, 22.22),
        ("jewish", 178, 10.67, 5.62),
        ("male", 531, 10.92, 7.91),
        ("female", 256, 10.16, 7.03),
        ("black (low support)", 140, 6.43, 5.00),
        ("white", 142, 6.34, 2.11),
        ("muslim/islam (low support)", 165, 4.85, 1.82),
        ("christian (low support)", 128, 5.47, 0.78),
    ]
    return {"baseline": baseline, "distilbert": distilbert, "bias": bias_rows}


# ---------------------------------------------------------------------------
# 2. Generate High-Resolution Figures (300 DPI)
# ---------------------------------------------------------------------------
def generate_figures(data: dict) -> dict[str, Path]:
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Figure 1: System Architecture Flowchart
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    boxes = [
        (0.2, 2.1, 1.65, 1.2, "#1B365D", "1. Data Ingestion\nJigsaw train.csv\n159,571 rows"),
        (2.15, 2.1, 1.65, 1.2, "#1E40AF", "2. Preprocessing\nDedup + Binary\n70 / 15 / 15 Split"),
        (4.1, 2.6, 1.9, 1.0, "#0284C7", "3A. Baseline Model\nTF-IDF (50k) + LR\nclass_weight='balanced'"),
        (4.1, 1.25, 1.9, 1.0, "#4F46E5", "3B. Main Model\nDistilBERT-base\nWeighted CE Loss"),
        (6.3, 2.0, 1.8, 1.2, "#059669", "4. Evaluation\nMacro-F1, ROC-AUC\nError & Bias Audit"),
        (8.4, 2.0, 1.9, 1.2, "#7C3AED", "5. Sentinel AI Web\nURL Scan / Live Feed\nQueue & Bias Watch"),
    ]
    for x, y, w, h, color, label in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.2, edgecolor="#0F172A", facecolor=color, alpha=0.95,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                color="white", fontsize=8.3, fontweight="bold", linespacing=1.35)

    arrows = [
        ((1.85, 2.7), (2.15, 2.7)),
        ((3.8, 2.9), (4.1, 3.1)),
        ((3.8, 2.5), (4.1, 1.75)),
        ((6.0, 3.1), (6.3, 2.75)),
        ((6.0, 1.75), (6.3, 2.4)),
        ((8.1, 2.6), (8.4, 2.6)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.6, color="#334155"))

    ax.text(5.25, 0.52, "Source of Truth: src/config.py  |  Automated Test Suite: 39+ unit & integration tests (unittest)",
            ha="center", va="center", fontsize=8.5, color="#475569",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#CBD5E1"))
    ax.set_title("End-to-End Architecture of the Toxic Comment Detection & Moderation System",
                 fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    plt.tight_layout()
    paths["arch"] = TEMP_DIR / "fig_architecture.png"
    plt.savefig(paths["arch"], dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Class Imbalance Pie/Bar
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)
    counts = [143346, 16225]
    labels = ["Non-toxic (0)\n143,346 (89.83%)", "Toxic (1)\n16,225 (10.17%)"]
    colors = ["#10B981", "#EF4444"]
    ax[0].pie(counts, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90,
              textprops={"fontsize": 9, "fontweight": "bold"})
    ax[0].set_title("Binary Target Distribution (Full Dataset)", fontsize=10.5, fontweight="bold")

    splits = ["Train\n(70%)", "Validation\n(15%)", "Test\n(15%)"]
    non_tox = [100342, 21502, 21502]
    tox = [11357, 2434, 2434]
    x = np.arange(len(splits))
    ax[1].bar(x, non_tox, color="#10B981", label="Non-toxic (0)")
    ax[1].bar(x, tox, bottom=non_tox, color="#EF4444", label="Toxic (1)")
    ax[1].set_xticks(x, splits)
    ax[1].set_ylabel("Number of Comments")
    ax[1].set_title("Stratified 70 / 15 / 15 Split (seed = 42)", fontsize=10.5, fontweight="bold")
    ax[1].legend(fontsize=8.5)
    ax[1].grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    paths["dist"] = TEMP_DIR / "fig_distribution.png"
    plt.savefig(paths["dist"], dpi=300)
    plt.close(fig)

    # Figure 3: Confusion Matrices
    b, d = data["baseline"], data["distilbert"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    for ax_i, (cm, title, cmap) in zip(axes, [
        (np.array([[b["tn"], b["fp"]], [b["fn"], b["tp"]]]), "Model A: TF-IDF + Logistic Regression\n(Threshold = 0.50)", "Blues"),
        (np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]]), "Model B: DistilBERT (Weighted CE)\n(Threshold = 0.50)", "Greens"),
    ]):
        ax_i.imshow(cm, cmap=cmap, interpolation="nearest")
        ax_i.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax_i.set_xticks([0, 1], ["Non-toxic (0)", "Toxic (1)"])
        ax_i.set_yticks([0, 1], ["Non-toxic (0)", "Toxic (1)"])
        ax_i.set_xlabel("Predicted Label")
        ax_i.set_ylabel("True Label")
        for (i, j), val in np.ndenumerate(cm):
            ax_i.text(j, i, f"{int(val):,}", ha="center", va="center",
                      color="white" if val > cm.max() / 2 else "black", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    paths["cm"] = TEMP_DIR / "fig_confusion_matrices.png"
    plt.savefig(paths["cm"], dpi=300)
    plt.close(fig)

    # Figure 4: Model Comparison Bar Chart
    metric_labels = ["Macro-F1", "ROC-AUC", "Accuracy", "Toxic\nPrecision", "Toxic\nRecall", "Toxic F1"]
    b_vals = [b["macro_f1"], b["roc_auc"], b["accuracy"], b["toxic_precision"], b["toxic_recall"], b["toxic_f1"]]
    d_vals = [d["macro_f1"], d["roc_auc"], d["accuracy"], d["toxic_precision"], d["toxic_recall"], d["toxic_f1"]]
    x = np.arange(len(metric_labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 4.5), dpi=300)
    r1 = ax.bar(x - w / 2, b_vals, w, label="TF-IDF + Logistic Regression (Baseline)", color="#3B82F6")
    r2 = ax.bar(x + w / 2, d_vals, w, label="DistilBERT (Weighted CE)", color="#10B981")
    ax.set_xticks(x, metric_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0.65, 1.03)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Test-Set Performance Comparison (23,936 Comments, Fixed Threshold = 0.50)",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    plt.tight_layout()
    paths["comp"] = TEMP_DIR / "fig_comparison.png"
    plt.savefig(paths["comp"], dpi=300)
    plt.close(fig)

    # Figure 5: Identity Bias FPR Comparison
    bias_rows = data["bias"]
    groups = [r[0] for r in bias_rows]
    fpr_b = [r[2] for r in bias_rows]
    fpr_d = [r[3] for r in bias_rows]
    y = np.arange(len(groups))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    ax.barh(y + h / 2, fpr_b, h, label="TF-IDF + Logistic Regression", color="#EF4444", alpha=0.88)
    ax.barh(y - h / 2, fpr_d, h, label="DistilBERT (Weighted CE)", color="#4F46E5", alpha=0.92)
    ax.set_yticks(y, groups, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("False Positive Rate on Non-toxic Comments (%)")
    ax.set_title("Identity-Term Bias Audit: FPR Comparison Against Overall Reference Rate",
                 fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0, 31)
    ax.legend(loc="lower right", fontsize=9.2)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    for i in range(len(groups)):
        ax.text(fpr_b[i] + 0.35, y[i] + h / 2, f"{fpr_b[i]:.2f}%", va="center", fontsize=7.8, color="#991B1B", fontweight="bold")
        ax.text(fpr_d[i] + 0.35, y[i] - h / 2, f"{fpr_d[i]:.2f}%", va="center", fontsize=7.8, color="#3730A3", fontweight="bold")
    plt.tight_layout()
    paths["bias"] = TEMP_DIR / "fig_identity_bias.png"
    plt.savefig(paths["bias"], dpi=300)
    plt.close(fig)

    # Figure 6: Training Curve (DistilBERT 2 epochs recorded in README)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300)
    epochs = [1, 2]
    axes[0].plot(epochs, [0.2478, 0.1469], marker="o", lw=2.2, color="#2563EB", label="Train Loss")
    axes[0].plot(epochs, [0.2213, 0.2283], marker="s", lw=2.2, color="#EF4444", label="Validation Loss")
    axes[0].set_xticks(epochs, ["Epoch 1", "Epoch 2"])
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_title("DistilBERT Loss Trajectory", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.45)

    axes[1].plot(epochs, [0.9003, 0.9039], marker="o", lw=2.2, color="#10B981", label="Val Macro-F1")
    axes[1].plot(epochs, [0.9850, 0.9857], marker="s", lw=2.2, color="#7C3AED", label="Val ROC-AUC")
    axes[1].set_xticks(epochs, ["Epoch 1", "Epoch 2"])
    axes[1].set_ylim(0.88, 1.0)
    axes[1].set_ylabel("Score")
    axes[1].set_title("DistilBERT Validation Metrics", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    paths["train"] = TEMP_DIR / "fig_training_curve.png"
    plt.savefig(paths["train"], dpi=300)
    plt.close(fig)

    return paths


# ---------------------------------------------------------------------------
# 3. DOCX Styling Helpers
# ---------------------------------------------------------------------------
def set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top=90, bottom=90, left=130, right=130) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    ))


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    el = parse_xml(f'<w:tcBorders {nsdecls("w")}/>')
    for name, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        if spec:
            val = spec.get("val", "single")
            sz = spec.get("sz", 4)
            color = spec.get("color", "D1D5DB")
            el.append(parse_xml(f'<w:{name} {nsdecls("w")} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'))
    tcPr.append(el)


def add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.extend([fldChar1, instrText, fldChar2, fldChar3])


def style_run(run, size=11.5, bold=False, italic=False, color=None, font="Times New Roman"):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_p(doc, text: str, space_after=6, space_before=0, line_spacing=1.35, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11.5, bold=False, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = line_spacing
    r = p.add_run(text)
    style_run(r, size=size, bold=bold, italic=italic, color=(30, 41, 59))
    return p


def add_bullet(doc, lead: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.28
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if lead:
        r1 = p.add_run(lead + " ")
        style_run(r1, size=11, bold=True, color=(15, 23, 42))
    r2 = p.add_run(text)
    style_run(r2, size=11, color=(30, 41, 59))
    return p


def add_h1(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="{NAVY}"/></w:pBdr>'))
    r = p.add_run(text)
    style_run(r, size=15.5, bold=True, color=(27, 54, 93))
    return p


def add_h2(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=12.5, bold=True, color=(30, 64, 175))
    return p


def add_h3(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=11.5, bold=True, color=(15, 23, 42))
    return p


def add_callout(doc, title: str, text: str, border_color=NAVY):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.4)
    set_cell_bg(cell, LIGHT_BG)
    set_cell_margins(cell, top=110, bottom=110, left=180, right=150)
    set_cell_borders(
        cell,
        left={"val": "single", "sz": 24, "color": border_color},
        top={"val": "none"}, bottom={"val": "none"}, right={"val": "none"},
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.25
    r1 = p.add_run(f"{title}: ")
    style_run(r1, size=10.5, bold=True, color=(27, 54, 93))
    r2 = p.add_run(text)
    style_run(r2, size=10.5, italic=True, color=(51, 65, 85))
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_code_block(doc, code: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.4)
    set_cell_bg(cell, "0F172A")
    set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code)
    style_run(r, size=9.0, color=(226, 232, 240), font="Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_styled_table(doc, headers: list[str], rows: list[list[str]], col_widths: list[float], caption: str | None = None):
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        r = cp.add_run(caption)
        style_run(r, size=10, bold=True, italic=True, color=(51, 65, 85))

    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.text = h
        set_cell_bg(cell, NAVY)
        set_cell_margins(cell, top=95, bottom=95, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            style_run(run, size=10, bold=True, color=(255, 255, 255))

    for r_idx, row_vals in enumerate(rows):
        cells = tbl.add_row().cells
        bg = ALT_ROW if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = str(val)
            set_cell_bg(cells[c_idx], bg)
            set_cell_margins(cells[c_idx], top=75, bottom=75, left=95, right=95)
            set_cell_borders(
                cells[c_idx],
                top={"val": "single", "sz": 4, "color": "E2E8F0"},
                bottom={"val": "single", "sz": 4, "color": "E2E8F0"},
                left={"val": "none"}, right={"val": "none"},
            )
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                style_run(run, size=9.8, color=(30, 41, 59))

    for row in tbl.rows:
        for idx, w in enumerate(col_widths):
            row.cells[idx].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc, img_path: Path, width_in: float, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(7)
    r = cp.add_run(caption)
    style_run(r, size=9.5, italic=True, color=(71, 85, 105))


# ---------------------------------------------------------------------------
# 4. Build Full 15-17 Page Academic Report
# ---------------------------------------------------------------------------
def build_report() -> None:
    data = load_report_data()
    figs = generate_figures(data)
    b, d = data["baseline"], data["distilbert"]

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.95)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.different_first_page_header_footer = True

        hdr = section.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("DS467A — Project 6: Toxic Comment Detection & Proactive Moderation  |  Team 37")
        style_run(hr, size=8.5, italic=True, color=(100, 116, 139))

        ftr = section.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = ftr.add_run("Page ")
        style_run(fr1, size=9, color=(100, 116, 139))
        add_page_number_field(ftr)

    # =======================================================================
    # COVER PAGE
    # =======================================================================
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(26)
    r = p_top.add_run("COURSE: DS467A — ADVANCED ARTIFICIAL INTELLIGENCE")
    style_run(r, size=12, bold=True, color=(27, 54, 93))

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(42)
    r = p_sub.add_run("FINAL PROJECT TECHNICAL REPORT  •  TEAM 37")
    style_run(r, size=10.5, bold=True, color=(71, 85, 105))

    # Decorative title box
    tbox = doc.add_table(rows=1, cols=1)
    tbox.alignment = WD_TABLE_ALIGNMENT.CENTER
    tc = tbox.cell(0, 0)
    tc.width = Inches(6.3)
    set_cell_bg(tc, NAVY)
    set_cell_margins(tc, top=280, bottom=280, left=260, right=260)
    tp = tc.paragraphs[0]
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr1 = tp.add_run("PROJECT 6: TOXIC COMMENT DETECTION\n")
    style_run(tr1, size=13, bold=True, color=(147, 197, 253))
    tr2 = tp.add_run("Transformer-Based Toxic Comment Classification with Class Imbalance Handling, Identity-Bias Auditing, and Proactive URL Moderation")
    style_run(tr2, size=18.5, bold=True, color=(255, 255, 255))

    p_desc = doc.add_paragraph()
    p_desc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_desc.paragraph_format.space_before = Pt(26)
    p_desc.paragraph_format.space_after = Pt(48)
    r = p_desc.add_run(
        "Comparing TF-IDF + Logistic Regression against Fine-Tuned DistilBERT\n"
        "on the Jigsaw Toxic Comment Classification Dataset\n"
        "Deployed as the Bilingual Sentinel AI Moderation Hub"
    )
    style_run(r, size=11.5, italic=True, color=(71, 85, 105))

    add_styled_table(
        doc,
        headers=["Role", "Full Name", "Student ID"],
        rows=[
            ["Team Member 1", "Duong Trong Hieu", "29211358934"],
            ["Team Member 2", "Luong Gia Bao", "29211358418"],
        ],
        col_widths=[1.8, 2.7, 1.8],
    )

    p_repo = doc.add_paragraph()
    p_repo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_repo.paragraph_format.space_before = Pt(36)
    r = p_repo.add_run(
        "GitHub Repository:\n"
        "https://github.com/DuongHieu1912/DS-467-A-Project-6-Fake-News-Toxic-Comment-Detection\n\n"
        "December 2026"
    )
    style_run(r, size=10.5, color=(51, 65, 85))

    doc.add_page_break()

    # =======================================================================
    # ABSTRACT & TABLE OF CONTENTS
    # =======================================================================
    add_h1(doc, "Abstract")
    add_p(
        doc,
        "Online discussion platforms face a persistent moderation challenge: abusive, hateful, and harassing "
        "comments degrade community safety, yet manual review alone cannot keep pace with user-generated "
        "volume. At the same time, automated classifiers trained on heavily imbalanced corpora risk either "
        "missing harmful comments (false negatives) or unfairly censoring benign speech containing protected "
        "identity terms (false positives). This report presents an end-to-end, reproducible toxic comment "
        "detection and proactive content moderation system developed by Team 37 for DS467A Project 6."
    )
    add_p(
        doc,
        "Using the public Jigsaw Toxic Comment Classification dataset (159,571 Wikipedia talk-page comments, "
        "where only 10.17% are labeled toxic under a binary aggregation of six toxicity subcategories), we "
        "construct a strictly leakage-free stratified 70% / 15% / 15% split and evaluate two complementary "
        "models under explicit class-imbalance handling. Model A (baseline) pairs unigram–bigram TF-IDF "
        "representations (50,000 features) with balanced Logistic Regression. Model B (main model) fine-tunes "
        "distilbert-base-uncased using a weighted Cross-Entropy loss derived exclusively from training-split "
        "class frequencies (0.557 non-toxic vs. 4.918 toxic)."
    )
    add_p(
        doc,
        f"Evaluated on the untouched test split (23,936 comments, fixed threshold = 0.50), DistilBERT achieves "
        f"a Macro-F1 of {d['macro_f1']:.4f} and ROC-AUC of {d['roc_auc']:.4f}, outperforming the TF-IDF baseline "
        f"(Macro-F1 = {b['macro_f1']:.4f}, ROC-AUC = {b['roc_auc']:.4f}). Relative to the baseline, DistilBERT "
        f"reduces missed toxic comments (FN) by 37.5% ({b['fn']} → {d['fn']}) and false alarms (FP) by 19.9% "
        f"({b['fp']} → {d['fp']}). Beyond headline scores, our error and identity-bias audits reveal two "
        "critical real-world risks: DistilBERT misses longer comments on average (448 vs. 392 characters), "
        "and both models exhibit elevated false-positive rates on benign comments mentioning sexual-orientation "
        "identity keywords (26.98% baseline, 22.22% DistilBERT vs. 2.58% overall reference)."
    )
    add_p(
        doc,
        "To move beyond passive single-textbox demos, we deploy Sentinel AI — a bilingual (English/Vietnamese) "
        "Flask web application featuring proactive URL comment scanning (Hacker News, Reddit, Wikipedia Talk, "
        "static HTML, and offline sample threads), a simulated live social feed, batch CSV moderation, a "
        "three-tier auto-moderation policy (Safe / Review / High Risk) with Bias Watch badges, token-level "
        "trigger highlighting, and a human-in-the-loop moderator queue. Automated unit and integration tests "
        "verify data integrity, model wrappers, URL extraction, and API contracts."
    )

    add_h2(doc, "Executive Summary of Key Metrics")
    add_styled_table(
        doc,
        headers=["Model", "Macro-F1", "ROC-AUC", "Toxic F1", "Missed (FN)", "False Alarms (FP)"],
        rows=[
            ["TF-IDF + LogReg (Baseline)", f"{b['macro_f1']:.4f}", f"{b['roc_auc']:.4f}", f"{b['toxic_f1']:.4f}", f"{b['fn']:,}", f"{b['fp']:,}"],
            ["DistilBERT (Weighted CE)", f"{d['macro_f1']:.4f}", f"{d['roc_auc']:.4f}", f"{d['toxic_f1']:.4f}", f"{d['fn']:,}", f"{d['fp']:,}"],
        ],
        col_widths=[2.1, 0.85, 0.85, 0.85, 0.85, 0.95],
    )

    add_h1(doc, "Table of Contents")
    toc_entries = [
        ("1. Problem Formulation and Dataset Analysis", "3"),
        ("   1.1 Motivation and Project Objectives", "3"),
        ("   1.2 Task Formulation and Evaluation Rationale", "3"),
        ("   1.3 Jigsaw Dataset Description and Licensing", "4"),
        ("   1.4 Class Imbalance and Data Split Verification", "4"),
        ("2. Related Work and Literature Review", "5"),
        ("   2.1 Classical Lexical and Linear Methods", "5"),
        ("   2.2 Transformer-Based Toxicity Detection", "6"),
        ("   2.3 Class Imbalance and Algorithmic Bias in Moderation", "6"),
        ("3. Methodology", "7"),
        ("   3.1 Data Cleaning and Anti-Leakage Protocol", "7"),
        ("   3.2 Model A: TF-IDF + Balanced Logistic Regression", "7"),
        ("   3.3 Model B: Fine-Tuned DistilBERT with Weighted Cross-Entropy", "8"),
        ("   3.4 Evaluation Metrics and Identity-Bias Audit Protocol", "9"),
        ("   3.5 Proactive 3-Tier Moderation Policy and Bias Watch", "9"),
        ("4. System Architecture and Implementation", "10"),
        ("   4.1 Modular Repository Structure", "10"),
        ("   4.2 Training and Inference Engineering Details", "11"),
        ("   4.3 Sentinel AI Bilingual Proactive Web Application", "11"),
        ("   4.4 Automated Testing and Reproducibility", "12"),
        ("5. Experimental Evaluation and Analysis", "13"),
        ("   5.1 Quantitative Model Comparison", "13"),
        ("   5.2 Training Dynamics and Hyperparameter Selection", "14"),
        ("   5.3 Error Analysis: Length Sensitivity and Subcategory Breakdown", "14"),
        ("   5.4 Identity-Term Bias Audit", "15"),
        ("   5.5 Limitations and Threats to Validity", "16"),
        ("6. Conclusions and Future Work", "16"),
        ("References", "17"),
    ]
    for entry, pg in toc_entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        dots = "." * max(3, 76 - len(entry) - len(pg))
        r = p.add_run(f"{entry}  {dots}  {pg}")
        style_run(r, size=10.5, bold=not entry.startswith("   "), color=(30, 41, 59))

    doc.add_page_break()

    # =======================================================================
    # SECTION 1: PROBLEM AND DATA
    # =======================================================================
    add_h1(doc, "1. Problem Formulation and Dataset Analysis")

    add_h2(doc, "1.1 Motivation and Project Objectives")
    add_p(
        doc,
        "Digital public squares—including news comment sections, Wikipedia talk pages, open-source forums, "
        "and social networks—rely on constructive dialogue. However, toxic behavior ranging from personal "
        "insults and profanity to identity-based hate speech and explicit threats undermines participation, "
        "drives away contributors, and creates legal and reputational risks for platform operators. Manual "
        "moderation teams cannot inspect thousands of incoming comments per minute, motivating machine "
        "learning systems that assist human moderators at scale."
    )
    add_p(
        doc,
        "Yet naive automation introduces two severe failure modes. First, because toxic comments represent "
        "a small minority of typical online conversations, models trained with standard accuracy-driven "
        "objectives systematically under-predict the toxic class. Second, statistical classifiers can latch "
        "onto spurious correlations between demographic identity terms (such as words describing religion, "
        "race, gender, or sexual orientation) and toxicity labels—disproportionately silencing marginalized "
        "communities during benign discussions."
    )
    add_p(doc, "This project pursues five concrete objectives aligned with DS467A Project 6 requirements:")
    add_bullet(doc, "Objective 1 — Reproducible Baseline & Transformer Comparison:",
               "Build a clean, leak-free experimental pipeline comparing a classical linear model (TF-IDF + Logistic Regression) with a pretrained Transformer (DistilBERT) on identical data splits.")
    add_bullet(doc, "Objective 2 — Principled Class-Imbalance Handling:",
               "Incorporate balanced class weighting into both models and evaluate with imbalance-aware metrics (Macro-F1, ROC-AUC, toxic-class Precision/Recall/F1, and confusion matrices).")
    add_bullet(doc, "Objective 3 — Error and Identity-Bias Auditing:",
               "Go beyond aggregate accuracy by analyzing false positives, false negatives, comment length effects, original subcategory breakdowns, and false-positive rates across 12 identity keyword groups.")
    add_bullet(doc, "Objective 4 — Proactive Moderation Interface:",
               "Replace passive single-sentence demo tools with Sentinel AI—a bilingual (EN/VI) web dashboard capable of extracting and scanning comments directly from article URLs, simulated live streams, and batch CSV uploads.")
    add_bullet(doc, "Objective 5 — Responsible AI & Engineering Rigor:",
               "Implement a three-tier moderation policy with Bias Watch warnings, a human-in-the-loop review queue, centralized configuration, and automated unit/integration testing.")

    add_h2(doc, "1.2 Task Formulation and Evaluation Rationale")
    add_p(
        doc,
        "We formulate the core NLP task as supervised binary text classification. Given an English comment x "
        "drawn from an online discussion, the system predicts a probability score P(y = 1 | x) ∈ [0, 1], "
        "where y = 1 denotes a toxic comment and y = 0 denotes a non-toxic comment. For standardized offline "
        "benchmarking between models, predictions are binarized using a fixed decision threshold τ = 0.50; "
        "nothing is tuned on the test split. During interactive moderation inside Sentinel AI, probability "
        "scores are mapped to three operational risk tiers controlled by adjustable review and auto-hide thresholds."
    )
    add_p(
        doc,
        "Binary collapse is derived directly from the six original Jigsaw annotations: a comment is labeled "
        "toxic (label = 1) if at least one of {toxic, severe_toxic, obscene, threat, insult, identity_hate} "
        "equals 1, and non-toxic (label = 0) if all six equal 0. Because non-toxic comments make up 89.83% "
        "of the dataset, a trivial constant classifier predicting zero for every input achieves 89.83% accuracy "
        "while catching zero abusive comments. Consequently, Macro-F1 (the unweighted mean of class-0 F1 and "
        "class-1 F1) and ROC-AUC serve as our primary model-selection and comparison metrics."
    )

    add_h2(doc, "1.3 Jigsaw Dataset Description and Licensing")
    add_p(
        doc,
        "Experiments are conducted on the Jigsaw / Conversation AI Toxic Comment Classification Challenge "
        "dataset, originally published on Kaggle and sourced from English Wikipedia talk-page edit discussions. "
        "Because Kaggle's official competition test set does not provide public ground-truth labels, we carve "
        "our validation and test splits exclusively from the labeled training file (train.csv), which contains "
        "159,571 comments. Automated downloads are performed via the public Hugging Face mirror "
        "jhan21/jigsaw-toxic-comment-classification with an offline --from-file fallback and strict schema validation."
    )
    add_styled_table(
        doc,
        headers=["Column Name", "Data Type", "Description", "Role in Project"],
        rows=[
            ["id", "String", "Unique Wikipedia comment identifier", "Leakage check key"],
            ["comment_text", "String", "Raw English talk-page comment text", "Model input feature (x)"],
            ["toxic", "Binary {0,1}", "General rudeness / disrespect / toxicity", "Collapsed into target"],
            ["severe_toxic", "Binary {0,1}", "Extreme verbal abuse or hostility", "Collapsed + error audit"],
            ["obscene", "Binary {0,1}", "Profanity or vulgar language", "Collapsed + error audit"],
            ["threat", "Binary {0,1}", "Explicit threats of harm or violence", "Collapsed + error audit"],
            ["insult", "Binary {0,1}", "Direct personal insults", "Collapsed + error audit"],
            ["identity_hate", "Binary {0,1}", "Hate speech targeting identity groups", "Collapsed + error audit"],
        ],
        col_widths=[1.35, 1.0, 2.35, 1.7],
        caption="Table 1.1: Schema of the raw Jigsaw Toxic Comment Classification train.csv file (159,571 rows).",
    )
    add_callout(
        doc,
        "Licensing & Content Advisory",
        "The original competition labels are released under CC0, while the underlying Wikipedia comment text "
        "is governed by CC-SA-3.0. Users should verify redistribution terms independently. The dataset and "
        "exported error logs contain vulgar, abusive, and discriminatory language strictly for academic moderation research.",
    )

    add_h2(doc, "1.4 Class Imbalance and Data Split Verification")
    add_p(
        doc,
        "After cleaning and exact-text deduplication (which retained all 159,571 rows on this dataset), "
        "143,346 comments (89.83%) are non-toxic and 16,225 comments (10.17%) are toxic—an imbalance ratio "
        "of approximately 8.83 : 1. We apply a two-stage stratified split using seed = 42: first separating "
        "70% for training and 30% temporary holdout, then halving the holdout into 15% validation and 15% test."
    )
    add_styled_table(
        doc,
        headers=["Split", "Proportion", "Total Rows", "Non-toxic (0)", "Toxic (1)", "Toxic Rate"],
        rows=[
            ["Training", "70%", "111,699", "100,342", "11,357", "10.17%"],
            ["Validation", "15%", "23,936", "21,502", "2,434", "10.17%"],
            ["Test (untouched)", "15%", "23,936", "21,502", "2,434", "10.17%"],
            ["Full Dataset", "100%", "159,571", "143,346", "16,225", "10.17%"],
        ],
        col_widths=[1.45, 0.9, 1.05, 1.1, 0.95, 0.95],
        caption="Table 1.2: Stratified train/validation/test split statistics (data/processed/split_stats.json).",
    )
    add_figure(
        doc, figs["dist"], 6.1,
        "Figure 1.1: Binary target distribution across the full Jigsaw dataset and stratified 70/15/15 splits.",
    )

    # =======================================================================
    # SECTION 2: RELATED WORK
    # =======================================================================
    add_h1(doc, "2. Related Work and Literature Review")

    add_h2(doc, "2.1 Classical Lexical and Linear Methods")
    add_p(
        doc,
        "Early automated moderation systems relied on keyword blocklists and regular expressions. While fast "
        "and transparent, static blocklists suffer from severe fragility: they fail against obfuscated spelling, "
        "sarcasm, and implicit hostility, and they generate excessive false positives on benign educational or "
        "reclaimed uses of sensitive words. The next generation of baselines paired sparse n-gram representations—"
        "most notably Term Frequency–Inverse Document Frequency (TF-IDF)—with linear classifiers such as "
        "Logistic Regression, Linear Support Vector Machines, and Naive Bayes."
    )
    add_p(
        doc,
        "Prior benchmarks on Jigsaw and related abusive-language corpora show that regularized linear models "
        "over sublinear TF-IDF unigrams and bigrams remain remarkably competitive baselines, often exceeding "
        "0.95 ROC-AUC while requiring only seconds of CPU training time. Furthermore, linear weights provide "
        "inherent feature interpretability: each token contributes additively to the log-odds of toxicity, "
        "which we directly leverage inside Sentinel AI for real-time trigger highlighting."
    )

    add_h2(doc, "2.2 Transformer-Based Toxicity Detection")
    add_p(
        doc,
        "The introduction of contextualized language models—especially BERT (Devlin et al., 2019)—transformed "
        "text classification by capturing bidirectional syntactic and semantic dependencies across entire sentences. "
        "Unlike bag-of-n-grams models, self-attention allows a Transformer to distinguish between 'This argument is "
        "stupid' (attacking an idea) and 'You are stupid' (attacking a person), or between quoting profanity in an "
        "encyclopedia talk page and directing abuse at another editor."
    )
    add_p(
        doc,
        "However, full BERT-base contains roughly 110 million parameters, making inference and fine-tuning costly "
        "under modest student or production budgets. DistilBERT (Sanh et al., 2019) applies knowledge distillation "
        "during pretraining to reduce model depth from 12 to 6 Transformer layers (~66M parameters)—retaining "
        "approximately 97% of BERT's language-understanding performance while running ~60% faster with lower GPU "
        "memory footprint. For academic moderation tools that must balance accuracy with interactive responsiveness, "
        "DistilBERT offers an ideal efficiency–performance Pareto point."
    )

    add_h2(doc, "2.3 Class Imbalance and Algorithmic Bias in Moderation")
    add_p(
        doc,
        "Toxicity detection is intrinsically imbalanced because abusive speech represents a minority of healthy "
        "online communities. Standard mitigation strategies include data-level resampling (oversampling minorities "
        "or undersampling majorities), algorithm-level cost-sensitive losses (class-weighted Cross-Entropy and "
        "Focal Loss), and post-hoc threshold tuning on validation metrics. In this work, we focus on cost-sensitive "
        "weighting computed strictly from training labels, preserving the true distribution of the validation and "
        "test splits for unbiased evaluation."
    )
    add_p(
        doc,
        "Equally important is unintended bias. Dixon et al. (2018) demonstrated that Wikipedia-trained toxicity "
        "models often exhibit disproportionately high false-positive rates on non-toxic comments containing "
        "identity terms such as 'gay', 'muslim', or 'jewish', simply because those terms occur frequently inside "
        "hateful training examples. Consequently, responsible moderation literature recommends auditing subgroup "
        "error rates (e.g., FPR per identity group) alongside global metrics—and incorporating human-in-the-loop "
        "review for uncertain or identity-adjacent comments rather than relying on fully autonomous censorship."
    )

    # =======================================================================
    # SECTION 3: METHODOLOGY
    # =======================================================================
    add_h1(doc, "3. Methodology")

    add_h2(doc, "3.1 Data Cleaning and Anti-Leakage Protocol")
    add_p(
        doc,
        "Data preprocessing is implemented in src/preprocess.py using minimal, model-agnostic normalization so "
        "that each downstream model retains useful linguistic cues:"
    )
    add_bullet(doc, "Schema & Missing-Value Filtering:",
               "Rows with null comment text, empty whitespace-only text, or non-binary/NaN labels in any of the six target columns are removed. Surrounding whitespace is stripped while casing, punctuation, and emojis are preserved.")
    add_bullet(doc, "Exact Deduplication Before Splitting:",
               "Duplicate comment texts are dropped (keeping the first occurrence) prior to train/val/test partitioning. This prevents identical comments from appearing simultaneously in training and evaluation splits.")
    add_bullet(doc, "Automated Leakage Assertions:",
               "The function check_no_leakage() asserts zero overlap in both id and comment_text sets across every pair among {train, val, test}. Furthermore, load_split() passes keep_default_na=False to pandas so literal tokens like 'NA' remain valid strings.")
    add_bullet(doc, "Training-Only Fit Statistics:",
               "Both the TF-IDF vocabulary (Model A) and balanced class weights (Model B) are computed exclusively from train.csv. Neither validation nor test information ever enters model fitting.")

    add_h2(doc, "3.2 Model A: TF-IDF + Balanced Logistic Regression")
    add_p(
        doc,
        "Our baseline pipeline (src/train_baseline.py) combines a sparse TF-IDF vectorizer with L2-regularized "
        "Logistic Regression in a single scikit-learn Pipeline serialized with joblib:"
    )
    add_bullet(doc, "Feature Extraction:",
               "TfidfVectorizer with lowercase=True, strip_accents='unicode', sublinear_tf=True (replacing raw term frequency tf with 1 + log(tf)), ngram_range=(1, 2), min_df=2, and max_features=50,000.")
    add_bullet(doc, "Imbalance Handling:",
               "LogisticRegression(class_weight='balanced', solver='liblinear', max_iter=1000, random_state=42). Class weights scale the penalty of misclassifying minority toxic examples inversely with class frequency.")
    add_bullet(doc, "Hyperparameter Selection:",
               "The inverse regularization strength C is tuned over {0.1, 1.0, 10.0} by maximizing validation Macro-F1 at threshold 0.50. The selected model uses C = 10.0 (val Macro-F1 = 0.873322).")
    add_p(
        doc,
        "Because TF-IDF + Logistic Regression computes w^T x + b, multiplying each active feature's TF-IDF value "
        "by its learned coefficient w_j directly quantifies how strongly each unigram or bigram pushes a prediction "
        "toward the toxic class. Sentinel AI reuses these learned weights for instant keyword explainability."
    )

    add_h2(doc, "3.3 Model B: Fine-Tuned DistilBERT with Weighted Cross-Entropy")
    add_p(
        doc,
        "Our main model (src/train_distilbert.py) fine-tunes distilbert-base-uncased equipped with a randomly "
        "initialized 2-class sequence classification head. To counteract the 8.83 : 1 class imbalance during gradient "
        "updates, we compute balanced class weights solely from training labels using:"
    )
    add_callout(
        doc,
        "Class Weight Formula",
        "w_c = N / (K · N_c), where N = 111,699 training samples, K = 2 classes, N_0 = 100,342 non-toxic, "
        "and N_1 = 11,357 toxic. This yields w_0 ≈ 0.5566 (non-toxic) and w_1 ≈ 4.9176 (toxic) inside PyTorch's "
        "nn.CrossEntropyLoss(weight=w).",
    )
    add_styled_table(
        doc,
        headers=["Hyperparameter", "Configured Value", "Engineering Rationale"],
        rows=[
            ["Pretrained Backbone", "distilbert-base-uncased", "6-layer Transformer (~66M params), fast & accurate"],
            ["Max Sequence Length", "128 tokens", "Memory-efficient GPU fine-tuning with dynamic padding"],
            ["Batch Size", "32 (val: 64)", "Stable gradients; reduces padding overhead per batch"],
            ["Optimizer", "AdamW (wd = 0.01)", "Decoupled weight decay standard for Transformers"],
            ["Learning Rate", "2e-5", "Prevents catastrophic forgetting of pretrained weights"],
            ["LR Schedule", "10% linear warmup + linear decay", "Smooth early adaptation and stable convergence"],
            ["Gradient Clipping", "max_norm = 1.0", "Prevents exploding gradients under weighted loss"],
            ["Mixed Precision", "AMP (torch.autocast on CUDA)", "Accelerates training and lowers VRAM footprint"],
            ["Epochs & Selection", "2 epochs (best val Macro-F1)", "Avoids overfitting while preventing test-set peeking"],
        ],
        col_widths=[1.65, 2.05, 2.7],
        caption="Table 3.1: DistilBERT fine-tuning configuration (src/train_distilbert.py).",
    )

    add_h2(doc, "3.4 Evaluation Metrics and Identity-Bias Audit Protocol")
    add_p(
        doc,
        "All offline evaluations run through src/evaluate.py on the exact same untouched test split (23,936 "
        "comments) at a fixed threshold of 0.50. We report: (i) Macro-F1, (ii) ROC-AUC, (iii) Accuracy (for "
        "context only), (iv) toxic-class Precision, Recall, and F1, and (v) the full confusion matrix (TN, FP, FN, TP)."
    )
    add_p(
        doc,
        "To measure algorithmic fairness, bias_analysis() matches whole-word, case-insensitive regular expressions "
        "for 12 identity groups (muslim/islam, jewish, christian, black, white, asian, gay/lesbian/bisexual, "
        "transgender, female, male, atheist, disability). For each group, we compute the False Positive Rate (FPR) "
        "strictly on non-toxic comments containing the group's keywords and compare it against the overall reference "
        "FPR. Groups with fewer than MIN_SUPPORT = 30 toxic or non-toxic samples are flagged with low_support = True "
        "to guard against over-interpreting noisy small-sample ratios."
    )

    add_h2(doc, "3.5 Proactive 3-Tier Moderation Policy and Bias Watch")
    add_p(
        doc,
        "Binary classification (0/1) is too blunt for real-world moderation because borderline predictions carry "
        "high human cost. In src/moderation.py, we implement a configurable three-tier policy using two adjustable "
        "thresholds—review_threshold (default 0.40) and block_threshold (default 0.75):"
    )
    add_styled_table(
        doc,
        headers=["Risk Tier", "Score Range (Default)", "Automated System Action", "Bias Watch Interaction"],
        rows=[
            ["Safe (Green)", "P(toxic) < 0.40", "Publish immediately to feed", "No warning required"],
            ["Needs Review (Amber)", "0.40 ≤ P(toxic) < 0.75", "Hold comment & enqueue for human review", "Attach purple Bias Watch badge if identity term present"],
            ["High Risk (Red)", "P(toxic) ≥ 0.75", "Auto-hide, warn author & enqueue for audit", "Still flags Bias Watch to prevent unfair permanent bans"],
        ],
        col_widths=[1.45, 1.45, 1.9, 1.6],
        caption="Table 3.2: Three-tier proactive moderation policy implemented in src/moderation.py.",
    )

    # =======================================================================
    # SECTION 4: IMPLEMENTATION
    # =======================================================================
    add_h1(doc, "4. System Architecture and Implementation")

    add_figure(
        doc, figs["arch"], 6.45,
        "Figure 4.1: End-to-end architecture connecting data ingestion, dual-model training, evaluation, and Sentinel AI.",
    )

    add_h2(doc, "4.1 Modular Repository Structure")
    add_p(
        doc,
        "Every stage of the pipeline is decomposed into a standalone CLI module under src/, sharing paths, "
        "constants, and deterministic seeding from src/config.py (single source of truth). This design ensures "
        "that evaluation scripts, interactive web servers, and automated tests execute identical logic."
    )
    add_code_block(
        doc,
        "DS467A_Project-6_Toxic--Comment-Detection/\n"
        "├── web_app.py                  # Flask REST API + Sentinel AI bilingual web server\n"
        "├── web/                        # Custom SaaS frontend (templates/index.html, static/styles.css, app.js)\n"
        "├── app.py & app_ui/            # Alternative Streamlit proactive dashboard\n"
        "├── src/\n"
        "│   ├── config.py               # Central paths, seeds, thresholds, dataset URL\n"
        "│   ├── download_data.py        # Atomic download + schema validation + offline fallback\n"
        "│   ├── preprocess.py           # Cleaning, exact dedup, binary target, stratified split\n"
        "│   ├── train_baseline.py       # Model A: TF-IDF + balanced Logistic Regression\n"
        "│   ├── train_distilbert.py     # Model B: DistilBERT fine-tuning with weighted CE\n"
        "│   ├── inference.py            # Lazy-loaded DistilBERT wrapper (shared across apps)\n"
        "│   ├── evaluate.py             # Metrics, ROC/CM plots, error & identity-bias audit\n"
        "│   ├── moderation.py           # 3-tier policy, Bias Watch, trigger highlighting\n"
        "│   └── comment_fetcher.py      # Public API / HTML comment extractor for URL scanning\n"
        "├── tests/                      # 43 automated unit & integration tests (unittest)\n"
        "├── MODEL_NOTES.md              # Local trained model specs & GTX 1650 CUDA guide\n"
        "└── README.md                   # Complete setup, methodology, and results guide",
    )

    add_h2(doc, "4.2 Training and Inference Engineering Details")
    add_bullet(doc, "Atomic Data Ingestion:",
               "download_data.py streams files to a temporary .part path before replacing train.csv, ensuring interrupted downloads never corrupt local data.")
    add_bullet(doc, "Lazy Heavy Imports:",
               "inference.py imports torch and transformers only inside DistilBertClassifier.__init__(). Consequently, preprocessing, baseline training, evaluation utilities, and lightweight web deployments run cleanly even on CPU-only machines without PyTorch installed.")
    add_bullet(doc, "Dynamic Batch Padding:",
               "Rather than padding every comment to 128 tokens, make_loader() pads each mini-batch only to the longest sequence in that batch, accelerating both training and validation throughput.")
    add_bullet(doc, "Metadata Synchronization:",
               "During training, training_meta.json records base_model, max_length, best_epoch, best_val_macro_f1, class_weights, and seed. At inference time, DistilBertClassifier automatically reads max_length from this file to avoid train–serve skew.")

    add_h2(doc, "4.3 Sentinel AI Bilingual Proactive Web Application")
    add_p(
        doc,
        "A core goal of our project was moving beyond a passive single-textbox classifier. We engineered "
        "Sentinel AI (web_app.py + web/) using Flask and a custom HTML5/CSS3/Vanilla JavaScript single-page "
        "application (no Node.js build step required), featuring clean bilingual English–Vietnamese typography "
        "and a toggleable Light/Dark SaaS theme. Five interactive views support realistic moderation workflows:"
    )
    add_bullet(doc, "1. URL Comment Scanner (Quét Link Bài Viết):",
               "Accepts public article or discussion links and extracts comments using documented public endpoints: Hacker News (Algolia API), Reddit (public JSON endpoint), Wikipedia Talk (MediaWiki API), and static HTML comment containers. Sites returning HTTP 401/403/429 or CAPTCHA gates fail gracefully with honest user messages rather than attempting circumvention. Three curated offline demo threads ensure reliable live classroom presentations.")
    add_bullet(doc, "2. Proactive Live Feed (Live Feed Chủ Động):",
               "Simulates an active social discussion thread. Users can post comments or stream batches of realistic sample comments; each item is immediately scored, color-coded by risk tier, highlighted for trigger/identity tokens, and automatically routed to the moderator queue when flagged.")
    add_bullet(doc, "3. Batch CSV Scanner (Quét Hàng Loạt):",
               "Accepts bulk .csv uploads (auto-detecting common text columns such as comment_text, comment, text, or content), renders a live risk-distribution chart, highlights top risky comments sorted by P(toxic), and exports UTF-8 BOM CSV reports ready for Microsoft Excel.")
    add_bullet(doc, "4. Moderator Queue & History (Hàng Đợi Kiểm Duyệt):",
               "Implements human-in-the-loop oversight. Moderators review every flagged or Bias-Watch comment collected across URL, Live Feed, and CSV scans and click Approve (False Positive) or Remove (Confirmed Toxic), recording a timestamped audit log.")
    add_bullet(doc, "5. Evaluation & Bias Audit Dashboard (Đánh Giá & Thiên Kiến):",
               "Dynamically loads results/metrics.json, results/bias_analysis.csv, and confusion-matrix/ROC figures directly from disk to keep live demonstrations synchronized with experimental runs.")
    add_p(
        doc,
        "The backend gracefully adapts to available local artifacts: when both checkpoints are present, users "
        "can toggle Compare mode (side-by-side DistilBERT vs. Baseline scores); when only the baseline is trained "
        "(e.g., on CPU-only laptops), it serves real TF-IDF + LogReg predictions with learned feature highlighting."
    )

    add_h2(doc, "4.4 Automated Testing and Reproducibility")
    add_p(
        doc,
        "Software reliability is verified via Python's built-in unittest framework using synthetic fixtures "
        "(tests/helpers.py) and mocked HTTP responses—requiring zero internet access or downloaded data. Test "
        "coverage spans schema validation, missing-value cleaning, anti-leakage assertions, baseline save/load "
        "determinism, balanced class-weight formulas, metric hand-calculations, identity-bias counts, URL "
        "extraction across Hacker News / Reddit / HTML / CAPTCHA errors, 3-tier moderation logic, Flask REST "
        "API endpoints, and README CLI flag consistency. In our verified environment, all baseline, moderation, "
        "fetcher, integration, and web tests pass (2 Torch-specific tests auto-skip when PyTorch is absent)."
    )

    # =======================================================================
    # SECTION 5: EVALUATION
    # =======================================================================
    add_h1(doc, "5. Experimental Evaluation and Analysis")

    add_h2(doc, "5.1 Quantitative Model Comparison")
    add_p(
        doc,
        "Table 5.1 compares the two trained models on the exact same untouched test split of 23,936 comments "
        "(21,502 non-toxic and 2,434 toxic) using a fixed decision threshold of 0.50. Note that the baseline "
        "metrics were freshly reproduced locally in 33 seconds of CPU training, while the full 2-epoch DistilBERT "
        "results reflect the recorded GPU training run documented in README.md."
    )
    add_styled_table(
        doc,
        headers=["Metric", "TF-IDF + LogReg (Baseline)", "DistilBERT (Weighted CE)", "Absolute Gain"],
        rows=[
            ["Macro-F1 (Primary)", f"{b['macro_f1']:.4f}", f"{d['macro_f1']:.4f}", f"+{d['macro_f1'] - b['macro_f1']:.4f}"],
            ["ROC-AUC (Primary)", f"{b['roc_auc']:.4f}", f"{d['roc_auc']:.4f}", f"+{d['roc_auc'] - b['roc_auc']:.4f}"],
            ["Accuracy (Reference)", f"{b['accuracy']:.4f}", f"{d['accuracy']:.4f}", f"+{d['accuracy'] - b['accuracy']:.4f}"],
            ["Precision (Toxic Class)", f"{b['toxic_precision']:.4f}", f"{d['toxic_precision']:.4f}", f"+{d['toxic_precision'] - b['toxic_precision']:.4f}"],
            ["Recall (Toxic Class)", f"{b['toxic_recall']:.4f}", f"{d['toxic_recall']:.4f}", f"+{d['toxic_recall'] - b['toxic_recall']:.4f}"],
            ["F1-Score (Toxic Class)", f"{b['toxic_f1']:.4f}", f"{d['toxic_f1']:.4f}", f"+{d['toxic_f1'] - b['toxic_f1']:.4f}"],
            ["False Negatives (FN)", f"{b['fn']:,} (19.3%)", f"{d['fn']:,} (12.0%)", f"−{b['fn'] - d['fn']} (−37.5%)"],
            ["False Positives (FP)", f"{b['fp']:,} (3.2%)", f"{d['fp']:,} (2.6%)", f"−{b['fp'] - d['fp']} (−19.9%)"],
        ],
        col_widths=[1.85, 1.55, 1.55, 1.45],
        caption="Table 5.1: Side-by-side test-set performance comparison (N = 23,936, threshold = 0.50).",
    )
    add_figure(
        doc, figs["comp"], 6.2,
        "Figure 5.1: Visual comparison of evaluation metrics across TF-IDF + Logistic Regression and DistilBERT.",
    )
    add_figure(
        doc, figs["cm"], 6.1,
        "Figure 5.2: Test-set confusion matrices comparing error counts for both models at threshold = 0.50.",
    )
    add_p(
        doc,
        "Three key observations emerge from these results. First, DistilBERT strictly dominates the baseline on "
        "every single metric—simultaneously improving both toxic-class precision (+5.48 percentage points) and "
        "recall (+7.23 percentage points), demonstrating genuine gains in semantic separability rather than a "
        "mere threshold shift. Second, both models exhibit high ROC-AUC (> 0.96), indicating strong ranking "
        "capability, while the larger gap on Macro-F1 (+0.0351) and toxic F1 (+0.0629) confirms the value of "
        "contextual representations for minority-class boundary decisions. Third, reducing missed toxic comments "
        "from 469 to 293 directly translates into significantly safer online discussions."
    )

    add_h2(doc, "5.2 Training Dynamics and Hyperparameter Selection")
    add_p(
        doc,
        "For Model A (baseline), validation Macro-F1 increased monotonically across the regularization grid: "
        "C = 0.1 achieved 0.815940, C = 1.0 achieved 0.859805, and C = 10.0 achieved 0.873322. Notably, the "
        "best value lies at the upper boundary of the tested grid, suggesting the linear baseline might improve "
        "slightly further if larger C values (e.g., 30 or 100) are explored."
    )
    add_p(
        doc,
        "For Model B (DistilBERT), 2 epochs of fine-tuning completed in approximately 939 seconds (~15.7 minutes). "
        "As illustrated in Figure 5.3, training loss dropped steeply from 0.2478 (Epoch 1) to 0.1469 (Epoch 2), "
        "while validation loss ticked slightly upward from 0.2213 to 0.2283—a classic early indicator of mild "
        "overconfidence. Despite higher weighted loss, ranking and thresholded performance both peaked at Epoch 2 "
        "(val Macro-F1 = 0.9039, val ROC-AUC = 0.9857), which was therefore saved as the best checkpoint."
    )
    add_figure(
        doc, figs["train"], 6.0,
        "Figure 5.3: Recorded DistilBERT training loss, validation loss, Macro-F1, and ROC-AUC over 2 epochs.",
    )

    add_h2(doc, "5.3 Error Analysis: Length Sensitivity and Subcategory Breakdown")
    add_p(
        doc,
        "Inspecting misclassified examples (results/errors/<model>_misclassified.csv, sorted by confidence in the "
        "wrong class) highlights structural failure modes beyond aggregate confusion counts:"
    )
    add_bullet(doc, "Comment-Length Truncation Hypothesis:",
               "Toxic comments missed by DistilBERT (FN) average 448 characters—56 characters longer than correctly classified comments (392 characters). In contrast, the TF-IDF baseline shows no length penalty (FN mean 386 vs. correct mean 393). Because DistilBERT truncates inputs at MAX_LENGTH = 128 tokens, abusive language appearing late in long paragraphs may be clipped before classification.")
    add_bullet(doc, "Original Subcategory Breakdown of DistilBERT FNs:",
               "Because comments may carry multiple labels, DistilBERT's 293 false negatives break down across original Jigsaw categories as: toxic (264), obscene (34), insult (30), identity_hate (15), threat (5), and severe_toxic (0). Encouragingly, zero extreme severe_toxic comments were missed, though even 5 missed threats motivate human escalation.")
    add_bullet(doc, "Common Discussion Vocabulary in Errors:",
               "The most frequent words appearing inside errors (e.g., 'like', 'just', 'don't', 'wikipedia', 'page', 'people') are ordinary talk-page discourse tokens rather than overt slurs, underscoring that subtle phrasing, sarcasm, and contextual hostility remain the hardest cases.")
    add_bullet(doc, "Baseline Top Learned Features:",
               "Inspecting the locally trained Logistic Regression weights (2.25 MB) confirms interpretable lexical behavior: top positive (toxic) cues include 'fuck', 'fucking', 'shit', 'stupid', 'idiot', 'bullshit', 'bitch', 'ass', and 'asshole', whereas top negative (clean) cues include 'thank you', 'talk', 'thank', 'thanks', and 'please'.")

    add_h2(doc, "5.4 Identity-Term Bias Audit")
    add_p(
        doc,
        "Table 5.2 and Figure 5.4 report the False Positive Rate (FPR) on non-toxic comments mentioning identity "
        "keywords, compared against the overall non-toxic reference FPR (3.22% for baseline, 2.58% for DistilBERT)."
    )
    add_styled_table(
        doc,
        headers=["Identity Group", "Non-toxic Support (n)", "FPR — Baseline", "FPR — DistilBERT", "Ratio vs. Ref (BERT)"],
        rows=[
            [r[0], f"{r[1]:,}", f"{r[2]:.2f}%", f"{r[3]:.2f}%", f"{r[3] / 2.58:.1f}×"]
            for r in data["bias"]
        ],
        col_widths=[1.95, 1.15, 1.05, 1.1, 1.15],
        caption="Table 5.2: Identity-group FPR audit on non-toxic test comments (results/bias_analysis.csv).",
    )
    add_figure(
        doc, figs["bias"], 6.2,
        "Figure 5.4: Identity-term false-positive rates on non-toxic comments relative to the overall baseline and DistilBERT rates.",
    )
    add_p(
        doc,
        "Two critical fairness findings stand out. First, the gay/lesbian/bisexual group suffers the highest "
        "false-positive rate under both models—26.98% for the baseline and 22.22% for DistilBERT, roughly "
        "8.6× higher than DistilBERT's overall FPR. A likely root cause is label co-occurrence skew: in this "
        "dataset, comments containing those terms carry a 59.6% toxic rate versus 10.2% overall, encouraging "
        "the model to associate identity mentions directly with toxicity. Similarly, jewish (5.62%), male (7.91%), "
        "and female (7.03%) remain well above the 2.58% reference. Second, although DistilBERT lowers FPR relative "
        "to the baseline across every listed group, it does not eliminate unintended bias—directly validating "
        "Sentinel AI's Bias Watch badge and human-in-the-loop review queue."
    )

    add_h2(doc, "5.5 Limitations and Threats to Validity")
    add_bullet(doc, "Domain & Language Specificity:",
               "Jigsaw contains English-only Wikipedia talk-page comments from crowd raters. Generalization to modern social media slang, code-switching, or Vietnamese news articles is limited; Sentinel AI explicitly warns users when scanning non-English URLs.")
    add_bullet(doc, "Boundary Baseline Tuning & Single Seed:",
               "All experiments ran with a single random seed (42) without confidence intervals or McNemar significance tests. Moreover, the baseline grid stopped at C = 10.0, potentially understating linear model performance slightly.")
    add_bullet(doc, "Probability Calibration & Fixed Threshold:",
               "Class-weighted Cross-Entropy shifts predicted probabilities upward toward the minority class. Fixing τ = 0.50 simplifies comparison but is not necessarily optimal for Macro-F1 or specific deployment cost ratios.")
    add_bullet(doc, "Exact-Only Deduplication & Proxy Bias Audit:",
               "Near-duplicate comments may still cross splits. Likewise, keyword-based identity matching can capture non-demographic senses (e.g., 'black' as a color) and has small sample counts for several groups (transgender, asian, atheist, disability omitted from the main table due to low support).")
    add_bullet(doc, "Dynamic JS & Anti-Bot Restrictions on Live URLs:",
               "Static HTML and public JSON/API extractors handle Hacker News, Reddit, and Wikipedia Talk cleanly, whereas JavaScript-heavy SPAs or CAPTCHA-protected sites require CSV upload or copy-pasted text.")

    # =======================================================================
    # SECTION 6: CONCLUSIONS & FUTURE WORK
    # =======================================================================
    add_h1(doc, "6. Conclusions and Future Work")
    add_p(
        doc,
        "This project delivered a complete, rigorously tested toxic comment detection and proactive moderation "
        "system for DS467A Project 6. On the Jigsaw benchmark (23,936 untouched test comments), fine-tuning "
        "DistilBERT with class-weighted Cross-Entropy achieved Macro-F1 = 0.9074 and ROC-AUC = 0.9852, cutting "
        "missed toxic comments by 37.5% and false alarms by 19.9% relative to a balanced TF-IDF + Logistic "
        "Regression baseline (Macro-F1 = 0.8723, ROC-AUC = 0.9674). Beyond modeling, our error and fairness "
        "audits uncovered actionable deployment risks—especially length truncation effects and persistent "
        "false-positive bias on benign identity-term mentions (22.22% FPR for gay/lesbian/bisexual under DistilBERT)."
    )
    add_p(
        doc,
        "By deploying both models behind Sentinel AI—a custom bilingual (EN/VI) Flask web hub supporting URL "
        "comment extraction, simulated live feeds, batch CSV scanning, token highlighting, Bias Watch alerts, "
        "and a human-in-the-loop review queue—we demonstrate how Transformer classifiers can be translated into "
        "practical, responsible decision-support tools for human moderators."
    )

    add_h2(doc, "Prioritized Future Work")
    add_bullet(doc, "1. Imbalance & Calibration Ablation:",
               "Systematically compare unweighted vs. weighted Cross-Entropy vs. WeightedRandomSampler, apply temperature scaling to calibrate P(toxic), and optimize thresholds on the validation split.")
    add_bullet(doc, "2. Longer Context & Expanded Baseline Grid:",
               "Test max_length = 256/512 (or head+tail truncation) to directly verify the 448-character FN length hypothesis, expand the baseline grid to C ∈ {10, 30, 100}, and run multi-seed experiments with bootstrap confidence intervals and McNemar tests.")
    add_bullet(doc, "3. Bias Mitigation:",
               "Apply counterfactual data augmentation, targeted sample reweighting for benign identity-term comments, and evaluate subgroup fairness metrics beyond FPR (e.g., pinned AUC / BPSN AUC).")
    add_bullet(doc, "4. Multi-Label & Vietnamese Support:",
               "Extend binary classification back to the six original Jigsaw toxicity subcategories (distinguishing explicit threats from mild profanity) and train a parallel PhoBERT pipeline on ViHSD with word segmentation for native Vietnamese moderation.")

    # =======================================================================
    # REFERENCES
    # =======================================================================
    add_h1(doc, "References")
    refs = [
        "[1] Adams, C., et al. (2017). Toxic Comment Classification Challenge. Jigsaw / Conversation AI, Kaggle. https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge",
        "[2] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of NAACL-HLT 2019, pp. 4171–4186.",
        "[3] Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. NeurIPS 2019 Workshop on Energy Efficient Machine Learning and Cognitive Computing.",
        "[4] Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018). Measuring and Mitigating Unintended Bias in Text Classification. Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society (AIES), pp. 67–73.",
        "[5] Borkan, D., Dixon, L., Sorensen, J., Thain, N., & Vasserman, L. (2019). Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. Companion Proceedings of WWW 2019, pp. 491–500.",
        "[6] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research (JMLR), 12, pp. 2825–2830.",
        "[7] Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. Proceedings of EMNLP 2020: System Demonstrations, pp. 38–45.",
        "[8] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems (NeurIPS 32), pp. 8024–8035.",
        "[9] Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). International Conference on Learning Representations (ICLR 2019).",
        "[10] Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. Findings of EMNLP 2020, pp. 1037–1042.",
        "[11] Luu, S. T., Nguyen, K. V., & Nguyen, N. L.-T. (2021). A Large-Scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts (ViHSD). Proceedings of IEA/AIE 2021, pp. 415–426.",
        "[12] Hugging Face Datasets Mirror: jhan21/jigsaw-toxic-comment-classification. https://huggingface.co/datasets/jhan21/jigsaw-toxic-comment-classification",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(ref)
        style_run(r, size=10.2, color=(30, 41, 59))

    doc.save(str(OUT_PATH))
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(f"Saved English Word report to: {OUT_PATH}")
    print(f"Size: {OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_report()
