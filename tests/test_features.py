"""Kiểm thử extractor: shape, chuẩn hóa, vector 0, save/load (mục 8 của đặc tả)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.features.base import BaseFeatureExtractor
from src.features.hog import HOGExtractor


def _make_textured_images(count: int = 4, size: int = 160) -> list[np.ndarray]:
    """Tạo ảnh tổng hợp có đường biên và họa tiết để kiểm tra HOG."""
    rng = np.random.default_rng(123)
    images: list[np.ndarray] = []
    for i in range(count):
        img = rng.integers(30, 225, size=(size, size, 3), dtype=np.uint8)
        cv2.rectangle(img, (15 + i * 5, 15), (size - 20, size - 25), (255, 255, 255), 3)
        cv2.circle(img, (size // 2, size // 2), 30 + i * 4, (0, 0, 0), 3)
        cv2.line(img, (10, size - 10), (size - 10, 10), (200, 50, 50), 2)
        images.append(img)
    return images


def test_base_extractor_is_abstract():
    with pytest.raises(TypeError):
        BaseFeatureExtractor()


# ---------------------------------------------------------------- HOG

def test_hog_extract_shape_dtype_and_l2_norm():
    images = _make_textured_images(3)
    extractor = HOGExtractor()
    assert extractor.fit(images) is extractor

    vec = extractor.extract(images[0])
    assert vec.dtype == np.float32
    assert vec.shape == (8100,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    batch = extractor.extract_batch(images)
    assert batch.dtype == np.float32
    assert batch.shape == (3, 8100)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)


def test_hog_empty_image_returns_zero_vector_and_warns():
    extractor = HOGExtractor()
    blank = np.full((128, 128, 3), 128, dtype=np.uint8)
    with pytest.warns(UserWarning):
        vec = extractor.extract(blank)

    assert vec.dtype == np.float32
    assert vec.shape == (8100,)
    assert np.all(vec == 0.0)


def test_hog_save_and_load_roundtrip(tmp_path: Path):
    img = _make_textured_images(1)[0]
    extractor = HOGExtractor({"input_size": [128, 128], "padding_color": 0})
    expected = extractor.extract(img)

    cfg_path = tmp_path / "hog_config.json"
    extractor.save(cfg_path)

    loaded = HOGExtractor().load(cfg_path)
    actual = loaded.extract(img)
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-6)


def test_hog_default_resize_mode_is_center_crop():
    """Mặc định cắt vuông căn giữa; ảnh ngang giữ phần giữa, không có padding."""
    from src.features.hog import _center_crop_square_resize

    extractor = HOGExtractor()
    assert extractor.resize_mode == "center_crop_square"
    wide = np.zeros((100, 300), dtype=np.uint8)
    wide[:, 100:200] = 255  # phần giữa trắng, hai bên đen
    out = _center_crop_square_resize(wide, (128, 128))
    assert out.shape == (128, 128) and np.all(out == 255)


def test_hog_letterbox_option_pads_with_padding_color():
    """Tùy chọn letterbox: giữ tỷ lệ rồi padding; vùng padding phải đúng padding_color."""
    from src.features.hog import _letterbox_resize

    wide = np.full((50, 200), 255, dtype=np.uint8)
    out = _letterbox_resize(wide, (128, 128), padding_color=0)
    assert out.shape == (128, 128)
    assert np.all(out[:40] == 0) and np.all(out[-40:] == 0)  # dải padding trên/dưới
    assert np.all(out[64] == 255)  # nội dung ảnh giữ nguyên chiều ngang
