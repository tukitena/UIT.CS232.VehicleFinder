"""HOG extractor (mục 4.1).

Tiền xử lý: chuyển grayscale, resize giữ nguyên tỷ lệ khung hình về input_size
(mặc định 128x128) theo chế độ center_crop_square (mặc định: cắt vuông căn giữa, xe lấp đầy
khung, không có viền padding giả; tốt hơn letterbox trên Development, xem ADR-001) hoặc
letterbox (tùy chọn: giữ tỷ lệ rồi padding căn giữa bằng padding_color).
Trích xuất HOG bằng scikit-image (orientations=9, pixels_per_cell=(8,8),
cells_per_block=(2,2), block_norm='L2-Hys') -> vector 8.100 chiều, chuẩn hóa L2.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog

from src.features.base import BaseFeatureExtractor

logger = logging.getLogger(__name__)


def _to_grayscale_uint8(image: Any) -> np.ndarray:
    """Chuyển Path/str/PIL.Image/np.ndarray sang ảnh xám uint8."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return np.asarray(pil_img.convert("L"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("L"), dtype=np.uint8)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return image.astype(np.uint8, copy=False)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image.astype(np.uint8, copy=False), cv2.COLOR_RGB2GRAY)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image.astype(np.uint8, copy=False), cv2.COLOR_RGBA2GRAY)
        raise ValueError(f"Unsupported ndarray shape for image: {image.shape}")
    raise TypeError(f"Unsupported image input type: {type(image)}")


def _center_crop_square_resize(gray: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Cắt vuông căn giữa (giữ tỷ lệ 1:1, không tạo viền padding giả) rồi resize về target_hw."""
    target_h, target_w = target_hw
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Ảnh đầu vào có kích thước rỗng.")

    side = min(h, w)
    y_off = (h - side) // 2
    x_off = (w - side) // 2
    cropped = gray[y_off : y_off + side, x_off : x_off + side]
    interp = cv2.INTER_AREA if side > max(target_h, target_w) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _letterbox_resize(gray: np.ndarray, target_hw: tuple[int, int], padding_color: int = 0) -> np.ndarray:
    """Resize giữ nguyên tỷ lệ khung hình rồi padding căn giữa về (target_h, target_w)."""
    target_h, target_w = target_hw
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Ảnh đầu vào có kích thước rỗng.")

    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w), int(padding_color), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


class HOGExtractor(BaseFeatureExtractor):
    """Bộ trích xuất đặc trưng Histogram of Oriented Gradients (HOG)."""

    name = "hog"

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        raw_size = self.config.get("input_size", [128, 128])
        self.input_size: tuple[int, int] = (int(raw_size[0]), int(raw_size[1]))
        self.grayscale: bool = bool(self.config.get("grayscale", True))
        self.orientations: int = int(self.config.get("orientations", 9))
        raw_ppc = self.config.get("pixels_per_cell", [8, 8])
        self.pixels_per_cell: tuple[int, int] = (int(raw_ppc[0]), int(raw_ppc[1]))
        raw_cpb = self.config.get("cells_per_block", [2, 2])
        self.cells_per_block: tuple[int, int] = (int(raw_cpb[0]), int(raw_cpb[1]))
        self.block_norm: str = str(self.config.get("block_norm", "L2-Hys"))
        self.final_norm: str = str(self.config.get("final_norm", "L2"))
        self.padding_color: int = int(self.config.get("padding_color", 0))
        self.resize_mode: str = str(self.config.get("resize_mode", "center_crop_square"))

    @property
    def feature_dim(self) -> int:
        n_cells_y = self.input_size[0] // self.pixels_per_cell[0]
        n_cells_x = self.input_size[1] // self.pixels_per_cell[1]
        n_blocks_y = n_cells_y - self.cells_per_block[0] + 1
        n_blocks_x = n_cells_x - self.cells_per_block[1] + 1
        return (
            n_blocks_y
            * n_blocks_x
            * self.cells_per_block[0]
            * self.cells_per_block[1]
            * self.orientations
        )

    def extract(self, image) -> np.ndarray:
        """Trả về vector HOG float32, shape (8100,) với cấu hình mặc định, chuẩn hóa L2."""
        gray = _to_grayscale_uint8(image)
        if self.resize_mode == "center_crop_square":
            prepared = _center_crop_square_resize(gray, self.input_size)
        elif self.resize_mode == "letterbox":
            prepared = _letterbox_resize(gray, self.input_size, padding_color=self.padding_color)
        else:
            raise ValueError(f"Unsupported resize_mode: {self.resize_mode}")

        vec = hog(
            prepared,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm=self.block_norm,
            feature_vector=True,
        ).astype(np.float32, copy=False)

        if self.final_norm.upper() == "L2":
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = (vec / norm).astype(np.float32, copy=False)
            else:
                msg = "Ảnh đầu vào có vector HOG bằng 0 (ảnh đồng nhất); trả về zero_vector."
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
                vec = np.zeros_like(vec, dtype=np.float32)

        return vec

    def extract_batch(self, images: list) -> np.ndarray:
        """Trả về ma trận float32 shape (N, D)."""
        if not images:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        return np.vstack([self.extract(img) for img in images]).astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_size": list(self.input_size),
            "grayscale": self.grayscale,
            "orientations": self.orientations,
            "pixels_per_cell": list(self.pixels_per_cell),
            "cells_per_block": list(self.cells_per_block),
            "block_norm": self.block_norm,
            "final_norm": self.final_norm,
            "padding_color": self.padding_color,
            "resize_mode": self.resize_mode,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path) -> "HOGExtractor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.__init__(payload)
        return self
