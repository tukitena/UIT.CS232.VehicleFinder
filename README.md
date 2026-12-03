# VehicleFinder

Tìm kiếm ảnh phương tiện giao thông theo loại xe, dùng đặc trưng thủ công và đặc trưng học sâu.

- **Môn:** CS232 – Tính toán đa phương tiện
- **Tên tiếng Anh:** Vehicle Image Retrieval Using Handcrafted and Deep Visual Features
- **Thành viên:** `TBD` (họ tên – MSSV)

## Nguồn dữ liệu

- Bộ gốc: [Car Body Style Classification (CBSC)](https://huggingface.co/datasets/kitrofimov/cbsc)
- Revision đã ghim: `256ee233a8e4ed296ed15ae7a8a8972bb45f45f1`
- Bộ con gồm 50 ảnh Gallery (10 lớp × 5 ảnh) và 10 ảnh Evaluation độc lập (`E001`–`E010`, 1 ảnh/lớp), tạo bằng `scripts/prepare_dataset.py`. Gallery dùng seed 42; Evaluation dùng seed 43 và được kiểm tra trùng nguồn, SHA-256 và gần trùng bằng dHash với các ảnh đã chọn. Nguồn, ID và SHA-256 từng ảnh ghi trong `data/metadata.csv`.
- 10 truy vấn Evaluation (`data/evaluation_ground_truth.csv`) dùng ảnh ngoài Gallery, cùng nguồn CBSC và revision đã ghim. Mỗi truy vấn có 5 ID ảnh đúng trong Gallery, ghi ở cột `relevant_ids`. Không dùng Evaluation để chọn phương pháp hoặc tham số.
- Dataset card ghi ảnh thu thập từ Bing, Baidu, DuckDuckGo, Google Images và Reddit. Ảnh chỉ dùng cho mục đích học tập.

## Phương pháp

Hệ thống so sánh hai biểu diễn: **HOG** (đặc trưng thủ công) và **CLIP ViT-B/32** (đặc trưng học sâu).

HOG: grayscale, cắt vuông căn giữa rồi resize về 128 × 128 (center crop), 9 orientations, cell 8 × 8, block 2 × 2, L2-Hys, vector 8.100 chiều chuẩn hóa L2.

Độ đo: cosine similarity. Top-K = 5. Chỉ số chính: Hit@5.

CLIP dùng image encoder pretrained ViT-B/32, tiền xử lý theo checkpoint, vector 512 chiều chuẩn hóa L2. Tham số hai phương pháp nằm trong [configs/config.yaml](configs/config.yaml).

## Cài đặt

Yêu cầu: [uv](https://docs.astral.sh/uv/) và Python 3.12.

```powershell
uv sync
```

## Chạy

Tạo bộ dữ liệu (tải ảnh ứng viên vào `data/raw/`, xuất 50 ảnh vào `data/gallery/`, 10 ảnh vào `data/evaluation/`, metadata và ground truth Evaluation):

```powershell
uv run python scripts/prepare_dataset.py
```

Trích xuất vector Gallery cho HOG và CLIP (ghi `artifacts/*.npz`; lần đầu tải checkpoint CLIP ~338 MB):

```powershell
uv run python scripts/build_index.py
```

Đánh giá chính thức HOG và CLIP trên 10 truy vấn Evaluation độc lập ngoài Gallery (ghi vào `results/evaluation/`):

```powershell
uv run python scripts/run_experiments.py
```

Sinh báo cáo trực quan cho giảng viên từ kết quả đã lưu (không chạy lại mô hình):

```powershell
uv run python scripts/generate_evaluation_report.py
```

Mở [report.html](results/evaluation/report.html) bằng trình duyệt. Báo cáo có bảng 10 truy vấn, ảnh query, 5 ảnh phù hợp, Top-5 HOG/CLIP được đánh dấu đúng/sai và nhận xét một trường hợp chưa tốt. Ảnh được nhúng trong file nên có thể gửi riêng HTML để xem offline, hoặc dùng chức năng In của trình duyệt để lưu PDF ngang A4. Có thể đổi nơi xuất bằng `--output duong_dan/report.html`.

Giao diện tìm kiếm (cần chạy `build_index.py` trước): tải ảnh lên hoặc chọn ảnh từ Gallery / Evaluation (`E001`–`E010`), so sánh Top-5 của HOG và CLIP, xem kết quả đánh giá đã lưu:

```powershell
uv run streamlit run app.py
```

Kiểm thử:

```powershell
uv run pytest
```

## Kết quả

Evaluation (10 truy vấn độc lập ngoài Gallery, 5 ảnh đúng mỗi truy vấn):

| Phương pháp | Hit@5 | Precision@5 | Recall@5 | MRR@5 | Latency CPU (ms) |
|---|---:|---:|---:|---:|---:|
| HOG (center crop) | 0,40 | 0,10 | 0,10 | 0,320 | ≈ 14,3 |
| CLIP ViT-B/32 | 1,00 | 0,58 | 0,58 | 0,950 | ≈ 58,1 |

Kết quả chi tiết nằm trong `results/evaluation/`.
