"""Kiểm thử extractor: shape, chuẩn hóa, vector 0 (mục 8 của đặc tả). Stub."""

import pytest

from src.features.base import BaseFeatureExtractor


def test_base_extractor_is_abstract():
    with pytest.raises(TypeError):
        BaseFeatureExtractor()
