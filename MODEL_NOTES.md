# Ghi chú mô hình đã huấn luyện (`models/`)

Tài liệu này tóm tắt chính xác mô hình đang chạy trong giao diện **Sentinel AI** ([web_app.py](web_app.py)) và cách nâng cấp thêm **DistilBERT**.

---

## 1. Mô hình đang hoạt động hiện tại: Model A (Baseline)

* **Đường dẫn:** `models/baseline/tfidf_logreg.joblib` (**2.25 MB**)
* **Báo cáo huấn luyện:** `models/baseline/baseline_report.json`
* **Trạng thái trên web:** `available_models = ['baseline']`, **`is_demo_mode = False`** (đã thoát khỏi chế độ Demo Heuristic).
* **Tập dữ liệu huấn luyện:** Jigsaw Toxic Comment Classification (`data/raw/train.csv` — 159,571 bình luận tiếng Anh từ Wikipedia talk pages).
  * Chia tập phân tầng (stratified, `seed = 42`):
    * `train`: **111,699** dòng (toxic `10.17%`)
    * `val`: **23,936** dòng (toxic `10.17%`)
    * `test`: **23,936** dòng (toxic `10.17%`)
  * Nhãn nhị phân: `0` = sạch (cả 6 nhãn gốc đều bằng 0), `1` = độc hại (ít nhất 1 trong 6 nhãn `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` bằng 1).

### Cấu trúc & siêu tham số của pipeline
1. **Biểu diễn đặc trưng — `TfidfVectorizer`:**
   * `ngram_range = (1, 2)` (từ đơn và cặp 2 từ)
   * `max_features = 50,000` (fit chỉ trên tập `train`, tránh rò rỉ dữ liệu)
   * `min_df = 2`, `sublinear_tf = True`, `lowercase = True`, `strip_accents = "unicode"`
2. **Bộ phân loại — `LogisticRegression`:**
   * `class_weight = "balanced"` (xử lý mất cân bằng lớp `10.17%` toxic)
   * `solver = "liblinear"`, `max_iter = 1000`, `random_state = 42`
   * Dò siêu tham số `C` trên tập `val` theo `Macro-F1`:
     * `C = 0.1` → `0.815940`
     * `C = 1.0` → `0.859805`
     * **`C = 10.0` → `0.873322` (được chọn)**

### Kết quả thực tế trên tập `test` (23,936 bình luận, ngưỡng 0.5)
| Chỉ số | Giá trị |
|---|---|
| Macro-F1 | **0.8723** (`0.872318`) |
| ROC-AUC | **0.9674** (`0.967385`) |
| TN / FP | `20,809` / `693` |
| FN / TP | `469` / `1,965` |

File kết quả đầy đủ được sinh trong `results/`:
* `results/metrics.json`, `results/comparison.csv`
* `results/bias_analysis.csv`, `results/error_summary.json`
* `results/errors/baseline_misclassified.csv`
* `results/figures/confusion_matrix_baseline.png`, `results/figures/roc_curves.png`

### Điểm mạnh khi tích hợp vào web
* Tốc độ dự đoán cực nhanh trên CPU (~mili-giây/bình luận).
* Hỗ trợ **tô sáng từ khóa nghi ngờ thực sự** dựa trên trọng số học được của `LogisticRegression` (ví dụ từ khóa sạch: `thank you`, `thanks`, `talk`, `please`).

---

## 2. Model B (chưa có trên máy hiện tại): DistilBERT

Máy hiện tại **đã có GPU NVIDIA GeForce GTX 1650 (4 GB VRAM)** nhưng chưa cài `torch`/`transformers`. Khi muốn bổ sung **DistilBERT** để bật chế độ **so sánh song song (`DistilBERT + Baseline`)** trên web:

```powershell
# 1. Cài PyTorch bản CUDA (ví dụ CUDA 12.1) và transformers
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers

# 2. Fine-tune DistilBERT (chỉnh batch-size 16 cho an toàn với 4 GB VRAM)
python -m src.train_distilbert --epochs 2 --batch-size 16 --max-length 128

# 3. Đánh giá lại cả 2 mô hình và cập nhật biểu đồ vào results/
python -m src.evaluate
```

Sau khi chạy xong, khởi động lại `python web_app.py` — giao diện **Sentinel AI** sẽ tự động phát hiện `models/distilbert/best/` và bật chế độ **So sánh DistilBERT + Baseline**.

---

## 3. Lưu ý khi thuyết trình
* `C = 10.0` đang nằm ở biên trên của lưới dò `c_grid=(0.1, 1.0, 10.0)` nên baseline có thể còn tăng nhẹ nếu thử `C` lớn hơn.
* Dữ liệu gốc là tiếng Anh từ Wikipedia talk pages nên bình luận tiếng Việt hoặc chứa tiếng lóng mạng xã hội mới có thể giảm độ chính xác.
* Mô hình có `class_weight="balanced"` nên xác suất `P(toxic)` thiên về bắt lớp thiểu số; có thể kéo thanh trượt ngưỡng trên sidebar để điều chỉnh cân bằng Precision/Recall.
