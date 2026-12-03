"""Kiểm thử CLIP image encoder. Lần chạy đầu tải checkpoint ViT-B/32 (~338 MB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.features.clip_encoder import CLIPExtractor


@pytest.fixture(scope="module")
def extractor():
    return CLIPExtractor({"model_name": "ViT-B/32", "device": "cpu"})


def _image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (120, 200, 3), dtype=np.uint8)


def test_clip_extract_shape_dtype_and_l2_norm(extractor):
    vec = extractor.extract(_image())
    assert vec.dtype == np.float32 and vec.shape == (512,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_clip_batch_matches_single_and_input_types_agree(extractor, tmp_path: Path):
    images = [_image(0), _image(1)]
    batch = extractor.extract_batch(images)
    assert batch.dtype == np.float32 and batch.shape == (2, 512)
    path = tmp_path / "a.png"
    Image.fromarray(images[0]).save(path)
    for same in (images[0], Image.fromarray(images[0]), path, str(path), images[0].astype(np.float32) / 255):
        np.testing.assert_allclose(extractor.extract(same), batch[0], atol=1e-5)
    assert extractor.extract_batch([]).shape == (0, 512)


def test_clip_rejects_out_of_range_float(extractor):
    with pytest.raises(ValueError):
        extractor.extract(np.full((16, 16, 3), 200.0, dtype=np.float32))


def test_clip_save_and_load_roundtrip(extractor, tmp_path: Path):
    path = tmp_path / "clip.json"
    extractor.save(path)
    loaded = CLIPExtractor({"device": "cpu"}).load(path)
    np.testing.assert_allclose(loaded.extract(_image()), extractor.extract(_image()), atol=1e-6)
