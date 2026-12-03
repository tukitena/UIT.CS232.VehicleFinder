"""Giao diện Streamlit VehicleFinder (mục 6): tìm ảnh xe tương tự bằng HOG và CLIP.

Chạy: uv run python scripts/build_index.py   (một lần)
      uv run streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from PIL import Image, ImageOps

from src import search_service as svc

LABELS = {"hog": "HOG", "clip": "CLIP ViT-B/32"}
UPLOAD, FROM_GALLERY, FROM_EVALUATION = "Tải ảnh lên", "Chọn từ Gallery", "Chọn từ Evaluation"
METRIC_COLUMNS = {
    "hit_at_5": "Hit@5", "precision_at_5": "Precision@5", "recall_at_5": "Recall@5",
    "mrr_at_5": "MRR@5", "mean_query_latency_ms": "Latency (ms)",
}


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_extractor(method: str):
    return svc.create_extractor(method, svc.load_config())


@st.cache_resource(show_spinner="Đang tải index...")
def get_index(method: str, version: int):
    """version = thời điểm sửa file, để build lại index thì cache được làm mới."""
    return svc.load_method_index(method, svc.load_config())


@st.cache_data(show_spinner=False)
def thumbnail(path: str) -> Image.Image:
    """Ảnh hiển thị cùng khung 4:3 để các hàng thẳng nhau; không dùng để trích xuất."""
    with Image.open(path) as image:
        return ImageOps.pad(image.convert("RGB"), (320, 240), color="#f0f2f6")


def pick_query(cfg: dict, gallery: dict):
    """Trả về (ảnh, ID hiển thị, ID cần loại khỏi Gallery, nhãn lớp) hoặc None."""
    mode = st.sidebar.radio("Ảnh truy vấn", [UPLOAD, FROM_GALLERY, FROM_EVALUATION])
    if mode in (FROM_GALLERY, FROM_EVALUATION):
        images = gallery if mode == FROM_GALLERY else svc.load_evaluation(cfg)
        source = "Gallery" if mode == FROM_GALLERY else "Evaluation"
        if not images:
            st.info(f"Chưa có ảnh {source} để chọn.")
            return None
        image_id = st.sidebar.selectbox(
            f"Ảnh trong {source}", list(images), key=f"query_{source}",
            format_func=lambda i: f"{i} – {images[i]['class_name']}",
        )
        row = images[image_id]
        return row["path"], image_id, image_id if mode == FROM_GALLERY else None, row["class_name"]

    uploaded = st.sidebar.file_uploader("Ảnh phương tiện", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Tải một ảnh lên ở thanh bên, hoặc chọn ảnh từ Gallery / Evaluation.")
        return None
    data = uploaded.getvalue()
    try:
        image = svc.open_upload(data)
    except svc.InvalidImage as exc:
        st.error(str(exc))
        return None
    copy_id = svc.find_gallery_copy(data, gallery)
    if copy_id is not None:
        st.info(f"Ảnh này trùng khớp ảnh Gallery {copy_id} nên được loại khỏi kết quả.")
        return gallery[copy_id]["path"], copy_id, copy_id, gallery[copy_id]["class_name"]
    return image, None, None, None


def show_method(method: str, cfg: dict, gallery: dict, image, exclude_id, class_name) -> None:
    st.subheader(LABELS.get(method, method))
    path = svc.index_path(method, cfg)
    try:
        index = get_index(method, path.stat().st_mtime_ns if path.is_file() else 0)
        results = svc.search_image(get_extractor(method), index, image,
                                   top_k=int(cfg["top_k"]), exclude_id=exclude_id)
    except (svc.IndexUnavailable, svc.InvalidImage) as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # ví dụ không tải được checkpoint; phương pháp kia vẫn chạy
        st.error(f"Không chạy được {LABELS.get(method, method)}: {exc}")
        return

    if class_name is not None:
        correct = sum(gallery[r["image_id"]]["class_name"] == class_name for r in results)
        st.markdown(f"Đúng {correct}/{len(results)} ảnh cùng loại **{class_name}**")
    for column, result in zip(st.columns(int(cfg["top_k"])), results):
        row = gallery[result["image_id"]]
        with column:
            st.image(thumbnail(str(row["path"])), width="stretch")
            st.caption(f"#{result['rank']} · ID {result['image_id']} · {result['score']:.4f}")
            if class_name is None:
                st.markdown(row["class_name"])
            elif row["class_name"] == class_name:
                st.markdown(f":green[✓ {row['class_name']}]")
            else:
                st.markdown(f":red[✗ {row['class_name']}]")


def search_tab(cfg: dict, gallery: dict) -> None:
    query = pick_query(cfg, gallery)
    if query is None:
        return
    image, image_id, exclude_id, class_name = query
    st.subheader("Ảnh truy vấn")
    st.image(str(image) if image_id else image, width=240,
             caption=f"ID {image_id} · {class_name}" if image_id else "Ảnh tải lên")
    if class_name is None:
        st.caption("Ảnh tải lên chưa có ground truth nên không đánh dấu đúng/sai.")
    for method in svc.final_methods(cfg):
        show_method(method, cfg, gallery, image, exclude_id, class_name)
    st.caption("Điểm cosine của hai phương pháp thuộc hai không gian đặc trưng khác nhau, "
               "không so sánh trực tiếp và không phải xác suất đúng.")


def results_tab(cfg: dict) -> None:
    st.subheader("Evaluation – 10 truy vấn độc lập ngoài Gallery, 5 ảnh đúng/truy vấn")
    rows = svc.read_results(cfg, "evaluation", "metrics")
    if not rows:
        st.info("Chưa có kết quả. Chạy: uv run python scripts/run_experiments.py --mode evaluation")
    else:
        st.dataframe(
            [{"Phương pháp": r["method"],
              **{label: round(float(r[key]), 4) for key, label in METRIC_COLUMNS.items()}}
             for r in rows],
            hide_index=True,
        )

    per_query = svc.read_results(cfg, "evaluation", "per_query_metrics")
    if per_query:
        st.subheader("Evaluation theo từng truy vấn")
        st.dataframe(
            [{"Truy vấn": r["query_id"], "ID ảnh truy vấn": r["query_image_id"],
              "ID ảnh đúng trong Gallery": r["relevant_ids"].replace(";", ", "),
              "Loại xe": r["class_name"], "Phương pháp": r["method"],
              "Hit@5": int(float(r["hit_at_5"])),
              "Số ảnh đúng trong Top-5": round(float(r["precision_at_5"]) * int(cfg["top_k"])),
              "Loại của Top-5": r["top5_classes"].replace(";", ", ")}
             for r in sorted(per_query, key=lambda r: r["query_id"])],
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(page_title="VehicleFinder", layout="wide")
    st.title("VehicleFinder")
    st.caption("Tìm ảnh phương tiện cùng loại xe trong Gallery 50 ảnh: HOG và CLIP, cosine, Top-5.")
    cfg = svc.load_config()
    gallery = svc.load_gallery(cfg)
    search_page, results_page = st.tabs(["Tìm kiếm", "Kết quả đánh giá"])
    with search_page:
        search_tab(cfg, gallery)
    with results_page:
        results_tab(cfg)


main()
