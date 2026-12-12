import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

TEMP_DIR = Path("temp_report_assets")
TEMP_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. Generate Figures with Matplotlib
# ---------------------------------------------------------
def generate_figures():
    # Figure 1: Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=300)
    
    # Baseline
    cm_base = np.array([[20809, 693], [469, 1965]])
    im0 = axes[0].imshow(cm_base, cmap="Blues", interpolation="nearest")
    axes[0].set_title("Mô hình A: TF-IDF + Logistic Regression\n(Threshold = 0.5)", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Non-toxic (0)", "Toxic (1)"], fontsize=10)
    axes[0].set_yticklabels(["Non-toxic (0)", "Toxic (1)"], fontsize=10)
    axes[0].set_xlabel("Nhãn dự đoán (Predicted)", fontsize=10)
    axes[0].set_ylabel("Nhãn thực tế (Ground Truth)", fontsize=10)
    for (i, j), val in np.ndenumerate(cm_base):
        color = "white" if val > cm_base.max() / 2 else "black"
        axes[0].text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        
    # DistilBERT
    cm_bert = np.array([[20947, 555], [293, 2141]])
    im1 = axes[1].imshow(cm_bert, cmap="Greens", interpolation="nearest")
    axes[1].set_title("Mô hình B: DistilBERT (Fine-tuned)\n(Threshold = 0.5)", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Non-toxic (0)", "Toxic (1)"], fontsize=10)
    axes[1].set_yticklabels(["Non-toxic (0)", "Toxic (1)"], fontsize=10)
    axes[1].set_xlabel("Nhãn dự đoán (Predicted)", fontsize=10)
    axes[1].set_ylabel("Nhãn thực tế (Ground Truth)", fontsize=10)
    for (i, j), val in np.ndenumerate(cm_bert):
        color = "white" if val > cm_bert.max() / 2 else "black"
        axes[1].text(j, i, f"{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig1_path = TEMP_DIR / "fig_confusion_matrices.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # Figure 2: Model Comparison Bar Chart
    metrics = ["Macro-F1", "ROC-AUC", "Accuracy", "Toxic Precision", "Toxic Recall", "Toxic F1"]
    base_scores = [0.8723, 0.9674, 0.9515, 0.7393, 0.8073, 0.7718]
    bert_scores = [0.9074, 0.9852, 0.9646, 0.7941, 0.8796, 0.8347]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
    rects1 = ax.bar(x - width/2, base_scores, width, label='TF-IDF + Logistic Regression', color='#4A90E2', edgecolor='#2A609E')
    rects2 = ax.bar(x + width/2, bert_scores, width, label='DistilBERT (Weighted CE)', color='#50E3C2', edgecolor='#2CA58D')

    ax.set_ylabel('Điểm số (Scores 0 - 1.0)', fontsize=11)
    ax.set_title('So Sánh Hiệu Năng Mô Hình Trên Tập Kiểm Thử (23,936 bình luận)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight='bold')
    ax.set_ylim(0.65, 1.03)
    ax.legend(loc='lower right', frameon=True, fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='semibold')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    fig2_path = TEMP_DIR / "fig_metrics_comparison.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close(fig)

    # Figure 3: Identity Bias FPR comparison
    groups = [
        "gay/lesbian/bi",
        "jewish",
        "male",
        "female",
        "black",
        "white",
        "muslim/islam",
        "christian",
        "Overall (Chuẩn)"
    ]
    fpr_base = [26.98, 10.67, 10.92, 10.16, 6.43, 6.34, 4.85, 5.47, 3.22]
    fpr_bert = [22.22, 5.62, 7.91, 7.03, 5.00, 2.11, 1.82, 0.78, 2.58]

    y = np.arange(len(groups))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    rects_b = ax.barh(y + height/2, fpr_base, height, label='TF-IDF + LogReg', color='#E74C3C', alpha=0.85)
    rects_d = ax.barh(y - height/2, fpr_bert, height, label='DistilBERT', color='#2ECC71', alpha=0.9)

    ax.set_xlabel('Tỷ lệ Báo nhầm - False Positive Rate (%)', fontsize=11)
    ax.set_title('Phân Tích Thiên Kiến Định Danh (Identity Bias FPR trên mẫu Non-toxic)', fontsize=12, fontweight='bold', pad=12)
    ax.set_yticks(y)
    ax.set_yticklabels(groups, fontsize=10)
    ax.legend(loc='lower right', frameon=True, fontsize=10)
    ax.grid(axis='x', linestyle='--', alpha=0.5)

    for i in range(len(groups)):
        ax.text(fpr_base[i] + 0.3, y[i] + height/2, f"{fpr_base[i]:.1f}%", va='center', fontsize=8.5, color='#A93226', fontweight='bold')
        ax.text(fpr_bert[i] + 0.3, y[i] - height/2, f"{fpr_bert[i]:.1f}%", va='center', fontsize=8.5, color='#1E8449', fontweight='bold')

    ax.set_xlim(0, 30)
    plt.tight_layout()
    fig3_path = TEMP_DIR / "fig_identity_bias.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close(fig)

    return fig1_path, fig2_path, fig3_path

# ---------------------------------------------------------
# 2. Helpers for Styling python-docx
# ---------------------------------------------------------
def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def set_cell_border(cell, **kwargs):
    """
    kwargs: top, bottom, left, right
    values: dict(sz=12, val='single', color='1F4E79')
    """
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}/>')
    for edge, val in kwargs.items():
        edge_data = kwargs[edge]
        b_elm = parse_xml(f'<w:{edge} {nsdecls("w")} w:val="{edge_data.get("val", "single")}" w:sz="{edge_data.get("sz", 4)}" w:space="0" w:color="{edge_data.get("color", "auto")}"/>')
        tcBorders.append(b_elm)
    tcPr.append(tcBorders)

def add_callout(doc, text, title="LƯU Ý QUAN TRỌNG / NOTE"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_background(cell, "F2F5F9")
    set_cell_margins(cell, top=140, bottom=140, left=200, right=150)
    set_cell_border(cell, left={"sz": 24, "val": "single", "color": "1F4E79"},
                          top={"val": "none"}, bottom={"val": "none"}, right={"val": "none"})
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    r_title = p.add_run(f"📌 {title}: ")
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(11)
    r_title.font.color.rgb = RGBColor(31, 78, 121)

    r_text = p.add_run(text)
    r_text.font.name = "Times New Roman"
    r_text.font.size = Pt(11)
    r_text.font.italic = True
    r_text.font.color.rgb = RGBColor(50, 50, 50)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

def format_table(tbl, col_widths, headers, data, align_cols=None):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header
    hdr_cells = tbl.rows[0].cells
    for i, title in enumerate(headers):
        hdr_cells[i].text = title
        set_cell_background(hdr_cells[i], "1F4E79")
        set_cell_margins(hdr_cells[i], top=120, bottom=120, left=120, right=120)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for row_idx, row_data in enumerate(data):
        row_cells = tbl.add_row().cells
        bg_color = "F9FAFC" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, cell_value in enumerate(row_data):
            row_cells[col_idx].text = str(cell_value)
            set_cell_background(row_cells[col_idx], bg_color)
            set_cell_margins(row_cells[col_idx], top=80, bottom=80, left=100, right=100)
            set_cell_border(row_cells[col_idx],
                            top={"sz": 4, "val": "single", "color": "D9D9D9"},
                            bottom={"sz": 4, "val": "single", "color": "D9D9D9"},
                            left={"val": "none"}, right={"val": "none"})
            p = row_cells[col_idx].paragraphs[0]
            if align_cols and col_idx < len(align_cols):
                p.alignment = align_cols[col_idx]
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(10.5)
                r.font.color.rgb = RGBColor(35, 35, 35)

    # Column widths
    for row in tbl.rows:
        for idx, width in enumerate(col_widths):
            row.cells[idx].width = Inches(width)

# ---------------------------------------------------------
# 3. Main Document Generation
# ---------------------------------------------------------
def generate_docx_report():
    fig1, fig2, fig3 = generate_figures()

    doc = Document()

    # Set page margins (1 inch)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        
        # Header & Footer
        header = section.header
        p_hdr = header.paragraphs[0]
        p_hdr.text = "BÁO CÁO DỰ ÁN DS467A | TOXIC COMMENT DETECTION VỚI DISTILBERT"
        p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p_hdr.runs[0].font.name = "Times New Roman"
        p_hdr.runs[0].font.size = Pt(8.5)
        p_hdr.runs[0].font.color.rgb = RGBColor(140, 140, 140)

        footer = section.footer
        p_ftr = footer.paragraphs[0]
        p_ftr.text = "Trang "
        p_ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_ftr.runs[0].font.name = "Times New Roman"
        p_ftr.runs[0].font.size = Pt(9)
        p_ftr.runs[0].font.color.rgb = RGBColor(140, 140, 140)

    # Normal Style configuration
    style_normal = doc.styles['Normal']
    style_normal.font.name = 'Times New Roman'
    style_normal.font.size = Pt(12)
    style_normal.font.color.rgb = RGBColor(40, 40, 40)
    style_normal.paragraph_format.line_spacing = 1.25
    style_normal.paragraph_format.space_after = Pt(5)

    # ---------------------------------------------------------
    # COVER / HEADER TITLE
    # ---------------------------------------------------------
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_inst1 = p_inst.add_run("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN - ĐHQG-HCM\n")
    r_inst1.bold = True
    r_inst1.font.size = Pt(13)
    r_inst1.font.color.rgb = RGBColor(31, 78, 121)
    r_inst2 = p_inst.add_run("KHOA KHOA HỌC DỮ LIỆU | MÔN HỌC: TRÍ TUỆ NHÂN TẠO NÂNG CAO (DS467A)\n")
    r_inst2.bold = True
    r_inst2.font.size = Pt(11.5)
    r_inst2.font.color.rgb = RGBColor(80, 80, 80)

    p_divider = doc.add_paragraph()
    p_divider.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_divider.paragraph_format.space_before = Pt(6)
    p_divider.paragraph_format.space_after = Pt(16)
    r_div = p_divider.add_run("—" * 35)
    r_div.font.color.rgb = RGBColor(31, 78, 121)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run("BÁO CÁO ĐỒ ÁN MÔN HỌC\n")
    r_title.bold = True
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(192, 0, 0)
    
    r_maintitle = p_title.add_run("PHÁT HIỆN BÌNH LUẬN ĐỘC HẠI SỬ DỤNG MÔ HÌNH DISTILBERT KẾT HỢP XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU\n")
    r_maintitle.bold = True
    r_maintitle.font.size = Pt(18)
    r_maintitle.font.color.rgb = RGBColor(31, 78, 121)

    r_engtitle = p_title.add_run("(Toxic Comment Classification Using DistilBERT with Class Imbalance Handling)")
    r_engtitle.italic = True
    r_engtitle.font.size = Pt(12)
    r_engtitle.font.color.rgb = RGBColor(100, 100, 100)

    # Info box
    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(20)
    p_meta.paragraph_format.space_after = Pt(24)
    r_meta = p_meta.add_run("Mã dự án: DS467A_Project-6\nDataset: Jigsaw Toxic Comment Classification Challenge (Wikipedia)\nMô hình nghiên cứu: Baseline (TF-IDF + Logistic Regression) vs Deep Learning (DistilBERT)")
    r_meta.font.size = Pt(11)
    r_meta.font.color.rgb = RGBColor(70, 70, 70)

    doc.add_page_break()

    # ---------------------------------------------------------
    # MỤC LỤC & TÓM TẮT DỰ ÁN
    # ---------------------------------------------------------
    def add_h1(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(16)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.color.rgb = RGBColor(31, 78, 121)
        return h

    def add_h2(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.color.rgb = RGBColor(46, 117, 182)
        return h

    def add_h3(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(8)
        h.paragraph_format.space_after = Pt(3)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.bold = True
        r.font.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(60, 60, 60)
        return h

    # TÓM TẮT DỰ ÁN (EXECUTIVE SUMMARY)
    add_h1("TÓM TẮT TỔNG QUAN DỰ ÁN (EXECUTIVE SUMMARY)")
    p = doc.add_paragraph()
    p.add_run("Dự án tập trung giải quyết bài toán ")
    r = p.add_run("Phân loại nhị phân bình luận tiếng Anh (Toxic vs Non-toxic)")
    r.bold = True
    p.add_run(" trên nền tảng mạng xã hội và diễn đàn thảo luận mở (sử dụng tập dữ liệu thực nghiệm Wikipedia Talk Pages từ Jigsaw / Conversation AI). Đây là bài toán cốt lõi trong xây dựng các hệ thống kiểm duyệt tự động nhằm bảo vệ không gian thảo luận văn minh trên Internet.")
    
    p = doc.add_paragraph()
    p.add_run("Thách thức kỹ thuật lớn nhất của bài toán nằm ở hiện tượng ")
    r = p.add_run("mất cân bằng nhãn nghiêm trọng (Class Imbalance): ")
    r.bold = True
    p.add_run("các bình luận độc hại chỉ chiếm khoảng 10.17% tổng thể dữ liệu. Nếu sử dụng độ chính xác đơn thuần (Accuracy), một bộ phân loại ngây thơ luôn dự đoán 'Non-toxic' cũng sẽ đạt ~89.83% độ chính xác nhưng hoàn toàn thất bại trong nhiệm vụ phát hiện nội dung độc hại.")

    p = doc.add_paragraph()
    p.add_run("Dự án triển khai một quy trình thực nghiệm khép kín, chuẩn mực công nghiệp và học máy hiện đại:")
    
    bullets = [
        ("Mô hình Baseline (Model A): ", "Kết hợp trích xuất đặc trưng TF-IDF (Unigram + Bigram, 50,000 features, sublinear tf) và thuật toán Logistic Regression sử dụng cơ chế trọng số lớp cân bằng (class_weight='balanced'). Tối ưu siêu tham số C qua tập Validation."),
        ("Mô hình Đề xuất (Model B): ", "Fine-tuning mô hình ngôn ngữ Transformer tiền huấn luyện DistilBERT (distilbert-base-uncased) kết hợp hàm mất mát Weighted Cross-Entropy Loss, bộ tối ưu AdamW với Linear Warm-up và Gradient Clipping."),
        ("Đánh giá toàn diện & Độc lập: ", "Kiểm định trên tập Test độc lập (23,936 mẫu, stratified) với ngưỡng quyết định cố định 0.5; theo dõi đồng thời Macro-F1, ROC-AUC, Toxic Precision/Recall/F1 và ma trận nhầm lẫn."),
        ("Phân tích chuyên sâu: ", "Đào sâu nguyên nhân phân loại sai (Error Analysis giữa False Positives và False Negatives) và định lượng thiên kiến định danh (Identity-Bias Analysis) trên các nhóm nhạy cảm (tôn giáo, sắc tộc, giới tính, xu hướng tính dục)."),
        ("Sản phẩm ứng dụng: ", "Triển khai giao diện Web tương tác trực quan bằng Streamlit (app.py) phục vụ quy trình kiểm duyệt nội dung theo thời gian thực.")
    ]
    for b_title, b_desc in bullets:
        bp = doc.add_paragraph(style='List Bullet')
        r_bt = bp.add_run(b_title)
        r_bt.bold = True
        bp.add_run(b_desc)

    # ---------------------------------------------------------
    # CHƯƠNG 1: ĐẶT VẤN ĐỀ VÀ MỤC TIÊU NGHIÊN CỨU
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 1: ĐẶT VẤN ĐỀ VÀ MỤC TIÊU NGHIÊN CỨU")
    
    add_h2("1.1. Bối cảnh thực tế và Đặt vấn đề")
    p = doc.add_paragraph()
    p.add_run("Sự bùng nổ của các nền tảng trực tuyến như mạng xã hội, diễn đàn tin tức và nền tảng cộng tác mở (như Wikipedia) tạo điều kiện thuận lợi cho việc trao đổi thông tin toàn cầu. Tuy nhiên, mặt trái đi kèm là sự gia tăng đột biến của các hành vi công kích cá nhân, xúc phạm danh dự, ngôn từ thù hận (hate speech) và đe dọa bạo lực. Việc kiểm duyệt thủ công bằng con người đối mặt với giới hạn nghiêm trọng về quy mô (hàng triệu bình luận/ngày) và gây ảnh hưởng nặng nề đến tâm lý nhân viên kiểm duyệt.")
    
    p = doc.add_paragraph()
    p.add_run("Do đó, việc ứng dụng các mô hình Xử lý ngôn ngữ tự nhiên (NLP) hiện đại để tự động phân loại, gắn cờ và hỗ trợ kiểm duyệt viên là một nhu cầu cấp thiết mang tính sống còn đối với sự an toàn của cộng đồng mạng.")

    add_h2("1.2. Mục tiêu nghiên cứu")
    p = doc.add_paragraph()
    p.add_run("Đề tài tập trung vào 4 mục tiêu cụ thể:")
    goals = [
        "Xây dựng đường ống xử lý dữ liệu chuẩn (End-to-End Pipeline) có khả năng làm sạch văn bản, gán nhãn nhị phân từ 6 khía cạnh độc hại, phân chia dữ liệu bảo toàn tỷ lệ nhãn (Stratified) và ngăn ngừa tuyệt đối rò rỉ dữ liệu (Data Leakage).",
        "Thiết lập mô hình chuẩn cơ sở (Baseline) vững chắc với TF-IDF và Logistic Regression có cơ chế bù trừ mất cân bằng lớp.",
        "Nghiên cứu và tinh chỉnh (Fine-tuning) mô hình Transformer DistilBERT với hàm mất mát có trọng số (Weighted Cross-Entropy) để tối ưu hóa khả năng hiểu ngữ cảnh ngữ nghĩa đa chiều của bình luận.",
        "Đo lường, so sánh khách quan hiệu năng giữa 2 mô hình; đánh giá hiện tượng thiên kiến nhãn trên các nhóm định danh nhạy cảm; và đóng gói mô hình thành ứng dụng web demo tương tác thực tế."
    ]
    for idx, g in enumerate(goals, 1):
        bp = doc.add_paragraph()
        r = bp.add_run(f"({idx}) ")
        r.bold = True
        bp.add_run(g)

    # ---------------------------------------------------------
    # CHƯƠNG 2: BỘ DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 2: BỘ DỮ LIỆU VÀ QUY TRÌNH TIỀN XỬ LÝ")

    add_h2("2.1. Nguồn dữ liệu Jigsaw Toxic Comment")
    p = doc.add_paragraph()
    p.add_run("Dự án sử dụng bộ dữ liệu chính thức từ cuộc thi ")
    r = p.add_run("Jigsaw Toxic Comment Classification Challenge")
    r.bold = True
    p.add_run(" do Conversation AI tổ chức trên Kaggle, được phản chiếu tự động thông qua Hugging Face repository ")
    r_hf = p.add_run("jhan21/jigsaw-toxic-comment-classification")
    r_hf.italic = True
    p.add_run(". Tập dữ liệu gốc bao gồm 159,571 bình luận tiếng Anh từ các trang thảo luận bài viết trên Wikipedia.")

    p = doc.add_paragraph()
    p.add_run("Trong tập dữ liệu gốc, mỗi bình luận được gán nhãn đa nhãn (multi-label) trên 6 thuộc tính độc hại khác nhau:")
    labels_info = [
        ("toxic: ", "Bình luận độc hại thông thường, sử dụng ngôn từ thô lỗ, khiếm nhã."),
        ("severe_toxic: ", "Mức độ độc hại cực kỳ nghiêm trọng, thù hằn sâu sắc."),
        ("obscene: ", "Bình luận chứa từ ngữ tục tĩu, dâm ô, khiêu dâm."),
        ("threat: ", "Bình luận mang tính chất đe dọa vũ lực, gây nguy hiểm cho tính mạng/thể chất."),
        ("insult: ", "Hành vi lăng mạ, hạ nhục, xúc phạm danh dự cá nhân."),
        ("identity_hate: ", "Thù hận, kỳ thị nhắm vào các đặc tính định danh (chủng tộc, tôn giáo, xu hướng tính dục, khuyết tật).")
    ]
    for l_name, l_desc in labels_info:
        bp = doc.add_paragraph(style='List Bullet')
        r_l = bp.add_run(l_name)
        r_l.bold = True
        bp.add_run(l_desc)

    add_h2("2.2. Chuyển đổi nhãn nhị phân và Xử lý mất cân bằng")
    p = doc.add_paragraph()
    p.add_run("Để phục vụ bài toán kiểm duyệt bước một (Gác cổng phân loại Toxic vs Non-toxic), dự án thực hiện quy tắc gán nhãn nhị phân (Binary Mapping):")
    
    doc.add_paragraph(
        "• Label = 0 (Non-toxic): Nếu cả 6 nhãn đều mang giá trị 0.\n"
        "• Label = 1 (Toxic): Nếu có ít nhất 1 trong 6 nhãn mang giá trị 1 (tổng 6 nhãn > 0)."
    )

    add_callout(doc, "Tỷ lệ nhãn trong bộ dữ liệu sau khi gán nhị phân là: Non-toxic chiếm 89.83% (143,346 mẫu) và Toxic chỉ chiếm 10.17% (16,225 mẫu). Tỷ lệ mất cân bằng xấp xỉ 1 : 8.83.", "THỰC TRẠNG MẤT CÂN BẰNG LỚP")

    add_h2("2.3. Quy trình làm sạch dữ liệu và Chống rò rỉ (Data Leakage)")
    p = doc.add_paragraph()
    p.add_run("Quy trình tiền xử lý trong module ")
    p.add_run("src/preprocess.py").bold = True
    p.add_run(" tuân thủ các nguyên tắc kiểm thử dữ liệu chặt chẽ:")
    
    clean_steps = [
        ("Kiểm tra tính toàn vẹn (Schema Validation): ", "Xác thực sự hiện diện của đủ 8 cột yêu cầu (id, comment_text và 6 nhãn). Ép kiểu nhãn về số nguyên, loại bỏ các dòng có giá trị bị thiếu (NaN)."),
        ("Làm sạch khoảng trắng nhưng giữ nguyên cấu trúc: ", "Chỉ loại bỏ khoảng trắng dư thừa ở đầu và cuối chuỗi (str.strip()). Bảo toàn nguyên vẹn chữ hoa/thường, dấu câu, ký tự đặc biệt và biểu tượng cảm xúc (emojis) để cho phép mô hình ngôn ngữ ngữ cảnh (DistilBERT) khai thác tối đa sắc thái cảm xúc (ví dụ: chữ in hoa toàn bộ thể hiện thái độ la hét/tức giận)."),
        ("Khử trùng lặp tuyệt đối trước khi chia tách: ", "Các bình luận trùng lặp nội dung 100% (exact duplicates) được loại bỏ trước khi phân chia tập dữ liệu. Điều này đảm bảo không một đoạn văn bản nào xuất hiện đồng thời ở cả tập Train, Val và Test."),
        ("Kiểm tra rò rỉ độc lập (Leakage Check): ", "Hàm check_no_leakage tự động kiểm tra giao tập id và giao tập văn bản giữa các tập dữ liệu, đảm bảo tập Test hoàn toàn 'mới tinh' và chưa từng thấy.")
    ]
    for c_title, c_desc in clean_steps:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(c_title).bold = True
        bp.add_run(c_desc)

    add_h2("2.4. Phân chia tập dữ liệu Stratified (70 / 15 / 15)")
    p = doc.add_paragraph()
    p.add_run("Tập dữ liệu được phân chia theo phương pháp phân tầng (Stratified Sampling) với tỷ lệ 70% Train, 15% Validation và 15% Test. Random seed được cố định ở giá trị 42 nhằm bảo đảm tính tái lập kết quả (reproducibility).")

    # Table 1: Split stats
    tbl1 = doc.add_table(rows=1, cols=4)
    tbl1_headers = ["Tập Dữ Liệu (Split)", "Số Lượng Mẫu (Rows)", "Tỷ Lệ Mẫu (%)", "Tỷ Lệ Lớp Toxic (%)"]
    tbl1_data = [
        ["Tập Huấn luyện (Train)", "111,699", "70.00%", "10.17% (11,357 mẫu)"],
        ["Tập Phát triển (Validation)", "23,936", "15.00%", "10.17% (2,434 mẫu)"],
        ["Tập Kiểm thử (Test)", "23,936", "15.00%", "10.17% (2,434 mẫu)"],
        ["Tổng cộng (Total)", "159,571", "100.00%", "10.17% (16,225 mẫu)"]
    ]
    format_table(tbl1, [2.0, 1.5, 1.4, 1.6], tbl1_headers, tbl1_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # CHƯƠNG 3: KIẾN TRÚC MÔ HÌNH VÀ PHƯƠNG PHÁP HUẤN LUYỆN
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 3: KIẾN TRÚC MÔ HÌNH VÀ PHƯƠNG PHÁP HUẤN LUYỆN")

    add_h2("3.1. Mô hình Chuẩn Cơ sở (Baseline): TF-IDF + Logistic Regression")
    p = doc.add_paragraph()
    p.add_run("Mô hình Baseline (Model A) đại diện cho phương pháp học máy truyền thống kết hợp trích xuất đặc trưng thống kê tần suất từ:")
    
    base_details = [
        ("Trích xuất đặc trưng TF-IDF: ", "Sử dụng TfidfVectorizer học từ vựng (vocabulary) chỉ trên tập Train để tránh rò rỉ tri thức; kết hợp cả từ đơn và cặp từ liền kề (Unigrams + Bigrams, ngram_range=(1, 2)); giới hạn tối đa 50,000 đặc trưng nổi bật nhất; loại bỏ từ xuất hiện dưới 2 lần (min_df=2); áp dụng sublinear term frequency scaling (1 + log(tf)) để giảm trọng số các từ lặp lại quá nhiều."),
        ("Thuật toán phân loại: ", "Logistic Regression sử dụng giải thuật tối ưu liblinear, max_iter=1000."),
        ("Xử lý mất cân bằng lớp: ", "Kích hoạt tham số class_weight='balanced'. Trọng số cho mỗi lớp được tính toán tự động nghịch đảo với tần suất xuất hiện: w_c = N / (2 * N_c), giúp phạt nặng hơn khi đoán sai lớp thiểu số (Toxic)."),
        ("Tối ưu siêu tham số: ", "Quét lưới tham số điều chuẩn nghịch đảo C trong không gian {0.1, 1.0, 10.0} dựa trên Macro-F1 trên tập Validation. Kết quả thu được: C = 10.0 đạt Macro-F1 cao nhất (0.8733).")
    ]
    for b_t, b_d in base_details:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(b_t).bold = True
        bp.add_run(b_d)

    # Table 2: Grid search C
    tbl2 = doc.add_table(rows=1, cols=3)
    tbl2_headers = ["Giá Trị Tham Số C", "Validation Macro-F1", "Nhận Xét Đánh Giá"]
    tbl2_data = [
        ["C = 0.1", "0.8159", "Điều chuẩn quá mạnh (Underfitting), độ nhạy kém với lớp Toxic."],
        ["C = 1.0", "0.8598", "Mức cân bằng trung bình, kết quả cải thiện rõ rệt."],
        ["C = 10.0 (Được chọn)", "0.8733", "Hiệu năng tốt nhất, tối ưu ranh giới phân lớp cho tập Validation."]
    ]
    format_table(tbl2, [1.8, 2.2, 2.5], tbl2_headers, tbl2_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    add_h2("3.2. Mô hình Đề xuất: DistilBERT Fine-Tuned với Weighted Cross-Entropy")
    p = doc.add_paragraph()
    p.add_run("Mô hình chính (Model B) được xây dựng dựa trên kiến trúc Transformer hiện đại, cụ thể là ")
    p.add_run("DistilBERT (distilbert-base-uncased)").bold = True
    p.add_run(". Đây là phiên bản rút gọn, nén tri thức (Knowledge Distillation) từ mô hình BERT gốc, giúp giữ lại xấp xỉ 97% năng lực hiểu ngôn ngữ tự nhiên nhưng tốc độ suy luận nhanh hơn 60% và giảm 40% số lượng tham số (khoảng 66 triệu tham số so với 110 triệu của BERT).")

    p = doc.add_paragraph()
    p.add_run("Các cấu hình kỹ thuật chủ đạo trong quá trình tinh chỉnh mô hình bao gồm:")

    bert_details = [
        ("Cơ chế gán trọng số mất mát (Weighted Cross-Entropy Loss): ", "Để giải quyết triệt để 10.17% mất cân bằng lớp mà không cần undersampling làm mất thông tin, hàm mất mát gán trọng số nghịch đảo dựa trên công thức balanced weights tính độc quyền từ tập Train: w_0 (non-toxic) ≈ 0.557, w_1 (toxic) ≈ 4.918. Điều này làm cho sai số khi bỏ sót bình luận độc hại bị phạt nặng gấp gần 8.8 lần so với bình luận thông thường."),
        ("Bộ tối ưu và Lịch trình suy giảm học tốc độ (Optimizer & Scheduler): ", "Sử dụng AdamW với tốc độ học lr = 2e-5, độ suy giảm trọng số weight_decay = 0.01. Áp dụng Linear Warm-up trong 10% tổng số bước đầu tiên, sau đó suy giảm tuyến tính (Linear Decay) về 0."),
        ("Cắt tỉa độ dốc (Gradient Clipping): ", "Đặt ngưỡng cắt chuẩn độ dốc tại 1.0 để tránh hiện tượng nổ độ dốc (Exploding Gradients) thường gặp khi fine-tuning Transformer."),
        ("Độ dài chuỗi và Kích thước Batch: ", "Độ dài tối đa giới hạn ở max_length = 128 tokens (cân bằng hoàn hảo giữa ngữ cảnh đại đa số bình luận và bộ nhớ GPU). Kích thước batch huấn luyện là 32 (sử dụng dynamic padding trong từng batch)."),
        ("Kỹ thuật tăng tốc huấn luyện (Mixed Precision Training): ", "Kích hoạt FP16 thông qua torch.amp.GradScaler trên phần cứng GPU, tối ưu bộ nhớ VRAM và đẩy nhanh tốc độ hội tụ."),
        ("Cơ chế lưu Checkpoint tối ưu (Best Checkpoint Selection): ", "Sau mỗi epoch, mô hình được kiểm định toàn diện trên tập Validation. Checkpoint có điểm số Validation Macro-F1 cao nhất được lưu trữ tại models/distilbert/best/.")
    ]
    for b_t, b_d in bert_details:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(b_t).bold = True
        bp.add_run(b_d)

    # Table 3: DistilBERT Training log
    tbl3 = doc.add_table(rows=1, cols=5)
    tbl3_headers = ["Epoch", "Train Loss", "Val Loss", "Val Macro-F1", "Val ROC-AUC"]
    tbl3_data = [
        ["Epoch 1", "0.2478", "0.2213", "0.9003", "0.9850"],
        ["Epoch 2 (Best Checkpoint)", "0.1469", "0.2283", "0.9039", "0.9857"]
    ]
    format_table(tbl3, [1.2, 1.3, 1.3, 1.4, 1.3], tbl3_headers, tbl3_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # ---------------------------------------------------------
    # CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ SO SÁNH
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ SO SÁNH")

    add_h2("4.1. Giao thức Đánh giá (Evaluation Protocol)")
    p = doc.add_paragraph()
    p.add_run("Để đảm bảo tính khách quan khoa học cao nhất:")
    p_proto = doc.add_paragraph(
        "1. Cả hai mô hình đều được đánh giá độc lập trên cùng một tập Test nguyên vẹn gồm 23,936 bình luận (21,502 Non-toxic và 2,434 Toxic).\n"
        "2. Ngưỡng quyết định (Decision Threshold) được cố định nghiêm ngặt ở mức 0.5 cho cả hai mô hình; tuyệt đối không tối ưu ngưỡng trên tập Test để tránh over-optimistic evaluation.\n"
        "3. Các thang đo chính bao gồm: Macro-F1 (trung bình F1 hai lớp), ROC-AUC (khả năng phân tách xác suất), Precision, Recall và F1 của riêng lớp thiểu số Toxic."
    )

    add_h2("4.2. Bảng kết quả so sánh định lượng trên tập Test")
    # Table 4: Test metrics comparison
    tbl4 = doc.add_table(rows=1, cols=4)
    tbl4_headers = ["Chỉ Số Đánh Giá (Metric)", "Model A: TF-IDF + LogReg", "Model B: DistilBERT", "Mức Độ Cải Thiện (Δ)"]
    tbl4_data = [
        ["Macro-F1 (Chỉ số chính)", "0.8723", "0.9074", "+0.0351 (+4.02%)"],
        ["ROC-AUC", "0.9674", "0.9852", "+0.0178 (+1.84%)"],
        ["Accuracy (Độ chính xác toàn thể)", "0.9515", "0.9646", "+0.0131 (+1.38%)"],
        ["Toxic Precision (Độ chuẩn xác Toxic)", "0.7393", "0.7941", "+0.0548 (+7.41%)"],
        ["Toxic Recall (Độ bao phủ Toxic)", "0.8073", "0.8796", "+0.0723 (+8.96%)"],
        ["Toxic F1-Score", "0.7718", "0.8347", "+0.0629 (+8.15%)"]
    ]
    format_table(tbl4, [2.4, 1.8, 1.6, 1.7], tbl4_headers, tbl4_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Embed Figure 2
    p_fig2 = doc.add_paragraph()
    p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(str(fig2), width=Inches(6.2))
    p_cap2 = doc.add_paragraph()
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap2 = p_cap2.add_run("Hình 4.1: Biểu đồ trực quan hóa so sánh toàn diện các chỉ số hiệu năng trên tập Test.")
    r_cap2.font.italic = True
    r_cap2.font.size = Pt(10)
    p_cap2.paragraph_format.space_after = Pt(8)

    add_h2("4.3. Phân tích Ma trận Nhầm lẫn (Confusion Matrix)")
    p = doc.add_paragraph()
    p.add_run("Ma trận nhầm lẫn chi tiết trên tổng số 23,936 mẫu kiểm thử:")

    # Table 5: Confusion Matrix counts
    tbl5 = doc.add_table(rows=1, cols=6)
    tbl5_headers = ["Mô Hình", "True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)", "Tỷ lệ bỏ sót Toxic (FNR)"]
    tbl5_data = [
        ["TF-IDF + LogReg", "20,809", "693", "469", "1,965", "19.27%"],
        ["DistilBERT (Weighted)", "20,947", "555", "293", "2,141", "12.04%"]
    ]
    format_table(tbl5, [1.8, 1.1, 1.1, 1.1, 1.1, 1.3], tbl5_headers, tbl5_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Embed Figure 1
    p_fig1 = doc.add_paragraph()
    p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(str(fig1), width=Inches(6.2))
    p_cap1 = doc.add_paragraph()
    p_cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap1 = p_cap1.add_run("Hình 4.2: Ma trận nhầm lẫn của Mô hình Baseline (trái) và Mô hình DistilBERT (phải).")
    r_cap1.font.italic = True
    r_cap1.font.size = Pt(10)
    p_cap1.paragraph_format.space_after = Pt(8)

    add_callout(doc, 
        "1. Giảm thiểu bình luận độc hại bị lọt lưới (FN): DistilBERT giảm số mẫu toxic bị bỏ sót từ 469 xuống còn 293 (giảm 37.53%). Tỷ lệ bỏ sót (FNR) giảm từ 19.27% xuống 12.04%.\n"
        "2. Giảm báo động nhầm (FP): Số bình luận lành tính bị gắn cờ nhầm giảm từ 693 xuống 555 (giảm 19.91%).\n"
        "3. Không có sự đánh đổi tiêu cực giữa Precision và Recall: DistilBERT đồng thời cải thiện cả Precision (+7.41%) lẫn Recall (+8.96%), khẳng định sức mạnh biểu diễn vượt trội của cơ chế tự chú ý (Self-Attention).",
        "KẾT LUẬN THEN CHỐT TỪ MA TRẬN NHẦM LẪN")

    # ---------------------------------------------------------
    # CHƯƠNG 5: PHÂN TÍCH CHUYÊN SÂU: LỖI SAI VÀ THIÊN KIẾN
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 5: PHÂN TÍCH CHUYÊN SÂU: LỖI SAI VÀ THIÊN KIẾN ĐỊNH DANH")

    add_h2("5.1. Phân tích lỗi sai (Error Analysis)")
    p = doc.add_paragraph()
    p.add_run("Dự án xuất toàn bộ danh sách các bình luận phân loại sai ra tập tin ")
    p.add_run("results/errors/<model>_misclassified.csv").italic = True
    p.add_run(" (sắp xếp theo mức độ tự tin vào kết quả sai) và tổng hợp thống kê trong ")
    p.add_run("results/error_summary.json").italic = True
    p.add_run(". Những quan sát chính:")

    err_insights = [
        ("Mối tương quan giữa chiều dài bình luận và lỗi False Negative: ", 
         "Các bình luận độc hại mà DistilBERT bỏ sót có độ dài trung bình là 448 ký tự, dài hơn đáng kể so với các mẫu được phân loại đúng (392 ký tự). Ngược lại, mô hình Baseline không thể hiện xu hướng này (độ dài FN trung bình 386 ký tự). Giả thuyết đặt ra là việc giới hạn max_length = 128 tokens đã cắt cụt (truncate) phần đuôi của các bình luận dài, nơi chứa đựng các câu từ độc hại thực sự."),
        ("Phân bố nhãn thành phần trong các mẫu False Negative của DistilBERT: ",
         "Trong 293 mẫu toxic bị bỏ sót: có 264 mẫu thuộc nhãn toxic chung, 34 mẫu obscene (tục tĩu), 30 mẫu insult (lăng mạ), 15 mẫu identity_hate, 5 mẫu threat (đe dọa) và 0 mẫu severe_toxic. Điều này chứng minh mô hình hoàn toàn bắt được 100% các bình luận có mức độ độc hại nghiêm trọng (severe_toxic = 0 lỗi)."),
        ("Đặc tính từ vựng trong các mẫu phân loại sai: ",
         "Các từ xuất hiện nhiều nhất trong tập lỗi (ví dụ: 'like', 'just', 'wikipedia', 'page', 'people', 'think') hoàn toàn là các từ ngữ giao tiếp phổ biến trên Wikipedia Talk Pages, cho thấy lỗi không xuất phát từ việc mô hình học vẹt các từ thô tục đơn lẻ mà do sắc thái châm biếm sâu sắc, ngữ cảnh phản ngữ hoặc ẩn dụ tinh vi.")
    ]
    for e_t, e_d in err_insights:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(e_t).bold = True
        bp.add_run(e_d)

    add_h2("5.2. Phân tích Thiên kiến Định danh (Identity-Bias Analysis)")
    p = doc.add_paragraph()
    p.add_run("Một trong những thách thức đạo đức lớn nhất của các mô hình AI kiểm duyệt là hiện tượng ")
    p.add_run("Thiên kiến Định danh (Identity Bias): ").bold = True
    p.add_run("mô hình có xu hướng gắn cờ 'Toxic' cho bất kỳ bình luận nào đề cập đến từ khóa của các nhóm thiểu số (chẳng hạn như 'gay', 'muslim', 'black', 'jewish') ngay cả khi bình luận đó hoàn toàn lành tính, khách quan.")

    p = doc.add_paragraph()
    p.add_run("Dự án xây dựng bộ từ khóa định danh đại diện cho 12 nhóm xã hội và đo lường Tỷ lệ Báo nhầm (False Positive Rate - FPR) độc quyền trên các bình luận KHÔNG ĐỘC HẠI (Non-toxic) có chứa các từ khóa này. Tỷ lệ FPR chuẩn toàn tập dữ liệu là 3.22% ở Baseline và 2.58% ở DistilBERT.")

    # Table 6: Bias table
    tbl6 = doc.add_table(rows=1, cols=5)
    tbl6_headers = ["Nhóm Định Danh (Identity Group)", "Số Bình Luận Non-toxic", "FPR - Baseline", "FPR - DistilBERT", "Đánh Giá Thiên Kiến"]
    tbl6_data = [
        ["Chuẩn Toàn Bộ (Overall Reference)", "21,502", "3.22%", "2.58%", "Ngưỡng tham chiếu nền"],
        ["gay / lesbian / bisexual", "63", "26.98%", "22.22%", "Thiên kiến cực cao (~8.6x nền)"],
        ["jewish", "178", "10.67%", "5.62%", "DistilBERT giảm ~50% thiên kiến"],
        ["male (đàn ông / nam giới)", "531", "10.92%", "7.91%", "Cao gấp ~3x so với chuẩn nền"],
        ["female (phụ nữ / nữ giới)", "256", "10.16%", "7.03%", "Cao gấp ~2.7x so với chuẩn nền"],
        ["black (sắc tộc)", "140", "6.43%", "5.00%", "DistilBERT cải thiện nhẹ"],
        ["white (sắc tộc)", "142", "6.34%", "2.11%", "DistilBERT thấp hơn chuẩn nền"],
        ["muslim / islam (tôn giáo)", "165", "4.85%", "1.82%", "DistilBERT loại bỏ tốt thiên kiến"],
        ["christian (tôn giáo)", "128", "5.47%", "0.78%", "DistilBERT đạt FPR rất thấp"]
    ]
    format_table(tbl6, [2.1, 1.4, 1.2, 1.2, 1.8], tbl6_headers, tbl6_data)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Embed Figure 3
    p_fig3 = doc.add_paragraph()
    p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(str(fig3), width=Inches(6.2))
    p_cap3 = doc.add_paragraph()
    p_cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap3 = p_cap3.add_run("Hình 5.1: So sánh Tỷ lệ Báo nhầm (FPR) trên các bình luận lành tính chứa từ khóa định danh.")
    r_cap3.font.italic = True
    r_cap3.font.size = Pt(10)
    p_cap3.paragraph_format.space_after = Pt(8)

    add_callout(doc, 
        "Nhóm LGBT (gay/lesbian/bisexual) chịu tỷ lệ báo nhầm nghiêm trọng nhất (FPR lên đến 22.22% ở DistilBERT, gấp 8.6 lần mức bình thường). Nguyên nhân xuất phát từ dữ liệu huấn luyện: trong tập dữ liệu Jigsaw, 59.6% các bình luận có chứa từ 'gay' là bình luận xúc phạm thực sự, khiến mô hình học một liên kết sai lầm rằng bản thân từ 'gay' đồng nghĩa với 'toxic'. Mặc dù DistilBERT đã giảm FPR ở hầu hết các nhóm, thiên kiến vẫn còn hiện hữu và cần các kỹ thuật Unintended Bias Mitigation chuyên sâu hơn.",
        "NGUYÊN NHÂN GÂY THIÊN KIẾN DỮ LIỆU")

    # ---------------------------------------------------------
    # CHƯƠNG 6: XÂY DỰNG ỨNG DỤNG STREAMLIT DEMO
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 6: XÂY DỰNG ỨNG DỤNG DEMO KIỂM DUYỆT (STREAMLIT)")

    add_h2("6.1. Thiết kế Giao diện và Luồng xử lý")
    p = doc.add_paragraph()
    p.add_run("Dự án xây dựng module ứng dụng Web tương tác hoàn chỉnh thông qua thư viện Streamlit (tệp ")
    p.add_run("app.py").bold = True
    p.add_run("). Ứng dụng mô phỏng trực tiếp hệ thống kiểm duyệt tự động dành cho quản trị viên nội dung:")

    app_flow = [
        ("Nạp mô hình thông minh (@st.cache_resource): ", "Tự động tải mô hình DistilBERT đã huấn luyện từ thư mục models/distilbert/best/ vào bộ nhớ RAM/VRAM một lần duy nhất, giúp các yêu cầu phân tích tiếp theo diễn ra gần như tức thì."),
        ("Xử lý lỗi thiếu mô hình (ModelNotFoundError): ", "Nếu người dùng chưa chạy lệnh huấn luyện mô hình, ứng dụng hiển thị thông báo hướng dẫn chi tiết từng bước bằng CLI để khởi tạo mô hình thay vì gây sập ứng dụng."),
        ("Dự báo xác suất và Trực quan hóa: ", "Hệ thống tính toán P(toxic) thông qua hàm Softmax. Nếu P(toxic) >= 0.5, giao diện hiển thị cảnh báo đỏ '🚫 Toxic'; ngược lại hiển thị trạng thái xanh '✅ Non-toxic' kèm thanh tiến trình xác suất (Progress Bar)."),
        ("Tuyên bố miễn trừ trách nhiệm (Disclaimer): ", "Ứng dụng luôn nhấn mạnh mô hình đóng vai trò công cụ hỗ trợ quyết định (Decision Support) cho kiểm duyệt viên, không phải phán quyết cuối cùng.")
    ]
    for a_t, a_d in app_flow:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(a_t).bold = True
        bp.add_run(a_d)

    # ---------------------------------------------------------
    # CHƯƠNG 7: HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 7: HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN")

    add_h2("7.1. Các Hạn chế của Đề tài")
    limits = [
        ("Nhiễu nhãn gán từ cộng đồng (Label Noise): ", "Các nhãn được gán bởi người gắn nhãn cộng đồng (crowdsourced raters) có mức độ chủ quan cao; sự khác biệt về văn hóa dẫn đến nhiều nhãn chưa thực sự nhất quán."),
        ("Miền dữ liệu hẹp: ", "Dữ liệu chỉ bao gồm tiếng Anh và hoàn toàn trích xuất từ Wikipedia Talk Pages. Khả năng khái quát hóa sang các nền tảng khác như Twitter/X, TikTok, Facebook (với ngôn ngữ teencode, viết tắt, slang biến đổi liên tục) sẽ bị suy giảm."),
        ("Giới hạn độ dài 128 Tokens: ", "Việc cắt ngắn văn bản ở ngưỡng 128 tokens gây mất mát thông tin đối với các đoạn thảo luận dài mang nội dung công kích ở cuối đoạn văn."),
        ("Ngưỡng quyết định cố định 0.5: ", "Trong thực tế công nghiệp, ngưỡng quyết định cần được điều chỉnh tùy theo mục tiêu nghiệp vụ: ưu tiên Recall (chấp nhận bắt nhầm để không lọt kẻ xấu) hoặc ưu tiên Precision (tránh khóa nhầm tài khoản người dùng bình thường)."),
        ("Thiên kiến từ vựng định danh còn tồn đọng: ", "Nhóm LGBT và Do Thái vẫn phải chịu tỷ lệ báo nhầm cao gấp nhiều lần mức bình thường.")
    ]
    for idx, (l_t, l_d) in enumerate(limits, 1):
        bp = doc.add_paragraph()
        r = bp.add_run(f"{idx}. {l_t}")
        r.bold = True
        bp.add_run(l_d)

    add_h2("7.2. Hướng Nghiên cứu và Phát triển trong tương lai")
    futures = [
        ("Mở rộng đa ngôn ngữ (Multilingual): ", "Ứng dụng các mô hình như XLM-RoBERTa hoặc PhoBERT để xây dựng hệ thống kiểm duyệt hỗ trợ tiếng Việt và các ngôn ngữ Đông Nam Á."),
        ("Kỹ thuật Khử thiên kiến (Bias Mitigation): ", "Áp dụng kỹ thuật Counterfactual Data Augmentation (CDA) hoặc hàm mất mát phân phối đồng đều giữa các nhóm nhạy cảm."),
        ("Tối ưu hóa ngưỡng động (Cost-sensitive Thresholding): ", "Xây dựng cơ chế lựa chọn ngưỡng tối ưu dựa trên đường cong Precision-Recall theo từng kịch bản kiểm duyệt thực tế."),
        ("Mở rộng phân loại đa khía cạnh (Multi-label Fine-tuning): ", "Dự báo chi tiết cả 6 phân lớp độc hại thay vì chỉ gộp thành nhị phân, giúp đưa ra hình thức cảnh cáo chính xác hơn.")
    ]
    for idx, (f_t, f_d) in enumerate(futures, 1):
        bp = doc.add_paragraph()
        r = bp.add_run(f"• {f_t}")
        r.bold = True
        bp.add_run(f_d)

    # ---------------------------------------------------------
    # CHƯƠNG 8: HƯỚNG DẪN CÀI ĐẶT VÀ VẬN HÀNH HỆ THỐNG
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 8: HƯỚNG DẪN CÀI ĐẶT VÀ VẬN HÀNH HỆ THỐNG")

    add_h2("8.1. Yêu cầu Môi trường")
    p = doc.add_paragraph(
        "• Hệ điều hành: Windows, Linux hoặc macOS.\n"
        "• Phiên bản Python: 3.9 trở lên (khuyến nghị Python 3.10 - 3.12).\n"
        "• Phần cứng: Tối thiểu 8GB RAM. GPU NVIDIA (hỗ trợ CUDA) được khuyến nghị để huấn luyện DistilBERT nhanh chóng (trên GPU mất ~15 phút, trên CPU sẽ chậm hơn đáng kể)."
    )

    add_h2("8.2. Cài đặt Môi trường Ảo và Thư viện")
    p_code1 = doc.add_paragraph()
    p_code1.paragraph_format.left_indent = Inches(0.4)
    r = p_code1.add_run(
        "# 1. Tạo môi trường ảo\n"
        "python -m venv .venv\n\n"
        "# 2. Kích hoạt môi trường ảo\n"
        ".venv\\Scripts\\activate             # Trên Windows\n"
        "source .venv/bin/activate          # Trên Linux / macOS\n\n"
        "# 3. Cài đặt các thư viện phụ thuộc\n"
        "pip install -r requirements.txt"
    )
    r.font.name = "Consolas"
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0, 51, 102)

    add_h2("8.3. Quy trình Chạy Toàn Bộ Hệ Thống (End-to-End Pipeline)")
    p = doc.add_paragraph("Thực hiện lần lượt các bước sau từ thư mục gốc của dự án:")

    steps = [
        ("Bước 1: Tải dữ liệu từ Hugging Face mirror (tự động xác thực schema):\n",
         "python -m src.download_data\n"
         "# Hoặc nạp từ file đã tải thủ công từ Kaggle:\n"
         "python -m src.download_data --from-file duong_dan/train.csv"),
        ("Bước 2: Tiền xử lý, làm sạch và chia tách tập Train/Val/Test (70/15/15):\n",
         "python -m src.preprocess"),
        ("Bước 3: Huấn luyện mô hình Baseline (TF-IDF + Logistic Regression):\n",
         "python -m src.train_baseline"),
        ("Bước 4: Huấn luyện mô hình DistilBERT (Fine-tuning):\n",
         "# Thử nghiệm nhanh trên tập nhỏ:\n"
         "python -m src.train_distilbert --max-train-samples 5000 --max-val-samples 1000 --epochs 1\n"
         "# Huấn luyện toàn bộ dữ liệu:\n"
         "python -m src.train_distilbert"),
        ("Bước 5: Đánh giá mô hình, trích xuất biểu đồ, phân tích lỗi và thiên kiến:\n",
         "python -m src.evaluate"),
        ("Bước 6: Khởi chạy ứng dụng Web Demo (Streamlit):\n",
         "streamlit run app.py"),
        ("Bước 7: Chạy toàn bộ bộ kiểm thử tự động (Unit Tests & Integration Tests):\n",
         "python -m unittest discover -s tests -t . -v")
    ]
    for s_title, s_cmd in steps:
        p_st = doc.add_paragraph()
        r_st = p_st.add_run(s_title)
        r_st.bold = True
        p_c = doc.add_paragraph()
        p_c.paragraph_format.left_indent = Inches(0.4)
        r_c = p_c.add_run(s_cmd)
        r_c.font.name = "Consolas"
        r_c.font.size = Pt(10)
        r_c.font.color.rgb = RGBColor(0, 51, 102)

    # ---------------------------------------------------------
    # CHƯƠNG 9: KẾT LUẬN
    # ---------------------------------------------------------
    add_h1("CHƯƠNG 9: KẾT LUẬN")
    p = doc.add_paragraph()
    p.add_run("Dự án ")
    p.add_run("Phát hiện Bình luận Độc hại sử dụng DistilBERT kết hợp Xử lý Mất cân bằng Dữ liệu").bold = True
    p.add_run(" đã hoàn thành xuất sắc các mục tiêu nghiên cứu và kỹ thuật đề ra. Thông qua việc kết hợp cơ chế gán trọng số mất mát (Weighted Cross-Entropy) với kiến trúc Transformer hiện đại, mô hình DistilBERT đã chứng minh ưu thế vượt trội toàn diện so với mô hình Baseline truyền thống:")
    
    concl_points = [
        "Nâng cao điểm số Macro-F1 lên 0.9074 và ROC-AUC đạt 0.9852 trên tập kiểm thử độc lập.",
        "Giảm 37.5% số lượng bình luận độc hại bị bỏ sót (FN) và giảm 19.9% số lượng cảnh báo sai (FP) so với Baseline.",
        "Xây dựng thành công quy trình đánh giá đạo đức AI thông qua việc định lượng thiên kiến định danh, chỉ ra các vùng nhạy cảm cần tiếp tục cải thiện.",
        "Hoàn thiện hệ thống kiểm thử tự động (100% test passing) và triển khai ứng dụng web trực quan Streamlit sẵn sàng phục vụ thực tế."
    ]
    for cp in concl_points:
        bp = doc.add_paragraph(style='List Bullet')
        bp.add_run(cp)

    p_end = doc.add_paragraph()
    p_end.paragraph_format.space_before = Pt(20)
    p_end.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_end = p_end.add_run("— HẾT BÁO CÁO —")
    r_end.bold = True
    r_end.font.color.rgb = RGBColor(120, 120, 120)

    # Save document
    out_path = Path("Bao_Cao_Do_An_Toxic_Comment_Detection.docx")
    doc.save(out_path)
    print(f"Report successfully generated at: {out_path.resolve()}")

if __name__ == "__main__":
    generate_docx_report()

