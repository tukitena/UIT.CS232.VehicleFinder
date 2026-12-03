"""Logic của giao diện, tách khỏi Streamlit để kiểm thử được (doc/04 mục 4–8).

Nhãn lớp chỉ dùng để hiển thị và đánh dấu đúng/sai, không đi vào ranking.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from src.features.base import BaseFeatureExtractor
from src.retrieval.engine import search
from src.retrieval.index import load_index, save_index  # noqa: F401  (save_index dùng trong test)

ROOT = Path(__file__).resolve().parents[1]
REBUILD_COMMAND = "uv run python scripts/build_index.py"


class IndexUnavailable(Exception):
    """Index thiếu, hỏng hoặc không khớp config/dữ liệu hiện tại."""


class InvalidImage(Exception):
    """Ảnh đầu vào không dùng để tìm kiếm được."""


def load_config() -> dict:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def final_methods(cfg: dict) -> list[str]:
    return list(cfg["methods"])


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_gallery(cfg: dict) -> dict[str, dict]:
    """{image_id: {path, class_name, sha256}} theo thứ tự ID."""
    data_dir = ROOT / cfg["paths"]["data_dir"]
    rows = [r for r in _read_csv(ROOT / cfg["paths"]["metadata"]) if r["split"] == "gallery"]
    return {
        r["image_id"]: {"path": data_dir / r["filename"], "class_name": r["class_name"],
                        "sha256": r["sha256"]}
        for r in sorted(rows, key=lambda r: r["image_id"])
    }


def load_evaluation(cfg: dict) -> dict[str, dict]:
    """Ảnh Evaluation độc lập dùng làm truy vấn, không đưa vào index Gallery."""
    data_dir = ROOT / cfg["paths"]["data_dir"]
    rows = _read_csv(ROOT / cfg["paths"]["metadata"])
    return {
        r["image_id"]: {"path": data_dir / r["filename"], "class_name": r["class_name"]}
        for r in sorted(rows, key=lambda r: r["image_id"]) if r["split"] == "evaluation"
    }


def manifest_sha256(cfg: dict) -> str:
    return hashlib.sha256((ROOT / cfg["paths"]["metadata"]).read_bytes()).hexdigest()


def index_path(method: str, cfg: dict) -> Path:
    return ROOT / cfg["paths"]["artifacts_dir"] / f"{method}_features.npz"


def load_method_index(method: str, cfg: dict) -> dict:
    path = index_path(method, cfg)
    hint = f"Hãy tạo lại index: {REBUILD_COMMAND}"
    if not path.is_file():
        raise IndexUnavailable(f"Chưa có index {path.name}. {hint}")
    try:
        index = load_index(path)
    except Exception as exc:  # file hỏng có thể ném nhiều loại lỗi khác nhau
        raise IndexUnavailable(f"Không đọc được {path.name} ({exc}). {hint}") from exc
    if index["config"] != cfg["features"][method]:
        raise IndexUnavailable(f"{path.name} được tạo với cấu hình khác config hiện tại. {hint}")
    if (index["manifest_sha256"] != manifest_sha256(cfg)
            or index["image_ids"] != list(load_gallery(cfg))):
        raise IndexUnavailable(f"{path.name} không khớp data/metadata.csv hiện tại. {hint}")
    return index


def create_extractor(method: str, cfg: dict) -> BaseFeatureExtractor:
    # Import tại đây để lỗi torch/CLIP không làm hỏng phương pháp truyền thống.
    if method == "hog":
        from src.features.hog import HOGExtractor as extractor_class
    elif method == "clip":
        from src.features.clip_encoder import CLIPExtractor as extractor_class
    else:
        raise ValueError(f"Giao diện không hỗ trợ phương pháp: {method}")
    return extractor_class(cfg["features"][method])


def open_upload(data: bytes) -> Image.Image:
    """Đọc ảnh upload: áp dụng hướng xoay EXIF (ảnh điện thoại) rồi chuyển RGB."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:  # PIL ném OSError, SyntaxError, DecompressionBombError...
        raise InvalidImage("Không đọc được ảnh. Hãy chọn một tệp ảnh JPG, PNG hoặc WEBP hợp lệ.") from exc


def find_gallery_copy(data: bytes, gallery: dict[str, dict]) -> str | None:
    """ID ảnh Gallery trùng khớp tuyệt đối (SHA-256) với tệp upload (BR-02)."""
    digest = hashlib.sha256(data).hexdigest()
    return next((i for i, row in gallery.items() if row["sha256"] == digest), None)


def search_image(extractor: BaseFeatureExtractor, index: dict, image, top_k: int = 5,
                 exclude_id: str | None = None) -> list[dict]:
    vector = extractor.extract(image)
    if not np.any(vector):
        raise InvalidImage("Ảnh không có đặc trưng để so sánh (ví dụ ảnh một màu).")
    return search(vector, index["features"], index["image_ids"], top_k=top_k, exclude_id=exclude_id)


def read_results(cfg: dict, split: str, name: str) -> list[dict]:
    """Đọc results/<split>/<name>.csv; trả [] nếu chưa chạy thực nghiệm."""
    path = ROOT / cfg["paths"]["results_dir"] / split / f"{name}.csv"
    return _read_csv(path) if path.is_file() else []
