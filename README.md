# VehicleFinder

Tìm kiếm ảnh phương tiện giao thông theo loại xe, dùng đặc trưng thủ công và đặc trưng học sâu.

- **Môn:** CS232 – Tính toán đa phương tiện
- **Tên tiếng Anh:** Vehicle Image Retrieval Using Handcrafted and Deep Visual Features
- **Thành viên:** `TBD` (họ tên – MSSV)

## Nguồn dữ liệu

- Bộ gốc: [Car Body Style Classification (CBSC)](https://huggingface.co/datasets/kitrofimov/cbsc)
- Revision đã ghim: `256ee233a8e4ed296ed15ae7a8a8972bb45f45f1`
- Bộ con gồm 50 ảnh Gallery (10 lớp × 5 ảnh) và 10 ảnh Development độc lập (`D001`–`D010`, 1 ảnh/lớp), tạo bằng `scripts/prepare_dataset.py` với seed 42. Nguồn và SHA-256 từng ảnh ghi trong `data/metadata.csv`.
- Development dùng `data/development_ground_truth.csv` để chọn HOG hoặc SIFT + BoVW và khóa ADR-001. Chỉ sau đó mới đánh giá chính thức; không dùng Evaluation để chọn phương pháp hoặc tham số.
- 10 truy vấn Evaluation (`data/evaluation_ground_truth.csv`) lấy ảnh đầu mỗi lớp trong Gallery. Khi triển khai đánh giá phải loại chính ảnh truy vấn; mỗi query còn 4 ảnh đúng, còn Development có 5 ảnh đúng.
- Dataset card ghi ảnh thu thập từ Bing, Baidu, DuckDuckGo, Google Images và Reddit. Ảnh chỉ dùng cho mục đích học tập.

## Phương pháp

Nghiên cứu ba biểu diễn: HOG, SIFT + BoVW và CLIP ViT-B/32. Sản phẩm cuối cùng có hai biểu diễn: phương pháp truyền thống đã chọn trên tập Development là **HOG** (xem [ADR-001](doc/06_METHOD_SELECTION.md)) và CLIP ViT-B/32.

HOG: grayscale, cắt vuông căn giữa rồi resize về 128 × 128 (center crop), 9 orientations, cell 8 × 8, block 2 × 2, L2-Hys, vector 8.100 chiều chuẩn hóa L2.

Độ đo: cosine similarity. Top-K = 5. Chỉ số chính: Hit@5.

SIFT + BoVW hiện dùng grayscale, giữ tỷ lệ với cạnh dài tối đa 512 px, `nfeatures=500`, từ điển 128 words học bằng `MiniBatchKMeans` trên Gallery. Histogram được nhân TF-IDF (bật mặc định), rồi chuẩn hóa L2. Vocabulary và IDF chỉ học trên Gallery, dùng lại cho Development và Evaluation. Tham số được khai báo trong [configs/config.yaml](configs/config.yaml); giải thích TF-IDF/L2 tại [03_METHODOLOGY.md](doc/03_METHODOLOGY.md).

## Cài đặt

Yêu cầu: [uv](https://docs.astral.sh/uv/) và Python 3.12.

```powershell
uv sync
```

## Chạy

Tạo bộ dữ liệu (tải khoảng 64 ảnh ứng viên vào `data/raw/`, xuất 50 ảnh vào `data/gallery/`, 10 ảnh vào `data/development/`, metadata và hai file ground truth):

```powershell
uv run python scripts/prepare_dataset.py
```

So sánh HOG và SIFT + BoVW trên tập Development (ghi kết quả vào `results/development/`):

```powershell
uv run python scripts/run_experiments.py
```

Các lệnh dưới đây chưa được triển khai:

```powershell
uv run python scripts/build_index.py
uv run streamlit run app.py
```

Kiểm thử:

```powershell
uv run pytest
```

## Kết quả

Development (10 truy vấn, 5 ảnh đúng mỗi truy vấn):

| Phương pháp | Hit@5 | Recall@5 | MRR@5 | Latency (ms) |
|---|---:|---:|---:|---:|
| HOG (center crop) | 0,70 | 0,18 | 0,408 | ≈ 7,6 |
| HOG (letterbox, biến thể) | 0,50 | 0,14 | 0,267 | ≈ 7,6 |
| SIFT + BoVW | 0,50 | 0,12 | 0,278 | ≈ 23 |

HOG (center crop) được chọn theo quy tắc ADR-001 (thắng ở Hit@5). Evaluation: `TBD`. Xem [05_EXPERIMENTS.md](doc/05_EXPERIMENTS.md) và thư mục `results/`.

## Tài liệu

Bộ tài liệu nội bộ nằm trong `doc/`, bắt đầu từ [00_PROJECT_OVERVIEW.md](doc/00_PROJECT_OVERVIEW.md).
