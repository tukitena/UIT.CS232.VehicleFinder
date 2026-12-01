# VehicleFinder

Tìm kiếm ảnh phương tiện giao thông theo loại xe, dùng đặc trưng thủ công và đặc trưng học sâu.

- **Môn:** CS232 – Tính toán đa phương tiện
- **Tên tiếng Anh:** Vehicle Image Retrieval Using Handcrafted and Deep Visual Features
- **Thành viên:** `TBD` (họ tên – MSSV)

## Nguồn dữ liệu

- Bộ gốc: [Car Body Style Classification (CBSC)](https://huggingface.co/datasets/kitrofimov/cbsc)
- Revision bộ gốc: `TBD`
- Giấy phép: `TBD`
- Revision đã ghim: `256ee233a8e4ed296ed15ae7a8a8972bb45f45f1`
- Bộ con 50 ảnh Gallery được tạo từ bộ gốc bằng `scripts/prepare_dataset.py` (seed 42). 10 truy vấn Evaluation (`data/evaluation_ground_truth.csv`) là ảnh đầu của mỗi lớp trong tập 50 ảnh Gallery (tự động loại chính ảnh truy vấn khi đánh giá). Nguồn từng ảnh ghi trong `data/metadata.csv` (cột `original_filename` và `source`).
- Dataset card ghi ảnh thu thập từ Bing, Baidu, DuckDuckGo, Google Images và Reddit. Ảnh chỉ dùng cho mục đích học tập.

## Phương pháp

Nghiên cứu ba biểu diễn: HOG, SIFT + BoVW và CLIP ViT-B/32. Sản phẩm cuối cùng có hai biểu diễn: phương pháp truyền thống đã chọn trên tập Development (`TBD`, xem [ADR-001](doc/06_METHOD_SELECTION.md)) và CLIP ViT-B/32.

Độ đo: cosine similarity. Top-K = 5. Chỉ số chính: Hit@5.

## Cài đặt

Yêu cầu: [uv](https://docs.astral.sh/uv/) và Python 3.12.

```powershell
uv sync
```

## Chạy

Tạo bộ dữ liệu (tải các ảnh ứng viên từ Hugging Face vào `data/raw/` và xuất 50 ảnh vào `data/gallery/`):

```powershell
uv run python scripts/prepare_dataset.py
```

Các lệnh dưới đây chưa được triển khai:

```powershell
uv run python scripts/build_index.py
uv run python scripts/run_experiments.py
uv run streamlit run app.py
```

Kiểm thử:

```powershell
uv run pytest
```

## Kết quả

`TBD`. Xem [05_EXPERIMENTS.md](doc/05_EXPERIMENTS.md) và thư mục `results/`.

## Tài liệu

Bộ tài liệu nội bộ nằm trong `doc/`, bắt đầu từ [00_PROJECT_OVERVIEW.md](doc/00_PROJECT_OVERVIEW.md).
