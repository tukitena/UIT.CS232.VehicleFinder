"""Kiểm thử extractor: shape, chuẩn hóa, vector 0, save/load (mục 8 của đặc tả)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.features.base import BaseFeatureExtractor
from src.features.hog import HOGExtractor
from src.features.sift_bovw import SIFTBoVWExtractor, _to_grayscale


def _make_textured_images(count: int = 4, size: int = 160) -> list[np.ndarray]:
    """Tạo ảnh tổng hợp có nhiều góc cạnh/họa tiết để SIFT luôn bắt được keypoints."""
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


def test_sift_bovw_extract_before_fit_raises():
    extractor = SIFTBoVWExtractor({"vocabulary_size": 16})
    img = _make_textured_images(1)[0]
    with pytest.raises(RuntimeError):
        extractor.extract(img)


def test_sift_bovw_fit_extract_shape_dtype_and_l2_norm():
    images = _make_textured_images(4)
    extractor = SIFTBoVWExtractor({"vocabulary_size": 16, "kmeans_random_state": 42})
    extractor.fit(images)

    vec = extractor.extract(images[0])
    assert vec.dtype == np.float32
    assert vec.shape == (16,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    batch = extractor.extract_batch(images)
    assert batch.dtype == np.float32
    assert batch.shape == (4, 16)
    norms = np.linalg.norm(batch, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_sift_bovw_empty_image_returns_zero_vector_and_warns():
    images = _make_textured_images(4)
    extractor = SIFTBoVWExtractor(
        {"vocabulary_size": 16, "kmeans_random_state": 42, "empty_image_policy": "zero_vector"}
    )
    extractor.fit(images)

    blank = np.full((128, 128, 3), 128, dtype=np.uint8)
    with pytest.warns(UserWarning):
        vec = extractor.extract(blank)

    assert vec.dtype == np.float32
    assert vec.shape == (16,)
    assert np.all(vec == 0.0)


def test_sift_bovw_save_and_load_roundtrip(tmp_path: Path):
    images = _make_textured_images(4)
    extractor = SIFTBoVWExtractor({"vocabulary_size": 16, "kmeans_random_state": 42})
    extractor.fit(images)
    expected = extractor.extract(images[1])

    model_path = tmp_path / "sift_bovw.joblib"
    extractor.save(model_path)

    loaded = SIFTBoVWExtractor().load(model_path)
    actual = loaded.extract(images[1])
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-6)


def test_sift_bovw_deterministic_with_seed():
    images = _make_textured_images(4)
    ext1 = SIFTBoVWExtractor({"vocabulary_size": 16, "kmeans_random_state": 42}).fit(images)
    ext2 = SIFTBoVWExtractor({"vocabulary_size": 16, "kmeans_random_state": 42}).fit(images)

    assert np.allclose(ext1.extract_batch(images), ext2.extract_batch(images), atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 3, 4])
def test_normalized_float_image_matches_uint8(channels, dtype):
    rng = np.random.default_rng(42)
    shape = (64, 80) if channels is None else (64, 80, channels)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    actual = _to_grayscale(image.astype(dtype) / 255)
    np.testing.assert_array_equal(actual, _to_grayscale(image))


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_float_image_is_rejected(value):
    image = np.full((16, 16), value, dtype=np.float32)
    with pytest.raises(ValueError, match="finite.*\\[0, 1\\]"):
        _to_grayscale(image)


def test_float_query_matches_uint8_query():
    images = _make_textured_images()
    extractor = SIFTBoVWExtractor({"vocabulary_size": 16}).fit(images)
    expected = extractor.extract(images[0])
    actual = extractor.extract(images[0].astype(np.float32) / 255)
    assert np.isclose(np.linalg.norm(actual), 1)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_non_uint8_integer_image_is_rejected():
    with pytest.raises(TypeError, match="dtype uint8"):
        _to_grayscale(np.full((16, 16), 1000, dtype=np.uint16))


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
    """ADR-001: mặc định cắt vuông căn giữa; ảnh ngang giữ phần giữa, không có padding."""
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
