"""SIFT + BoVW extractor (mục 4.2). Stub: logic chưa triển khai.

Từ điển 128 visual words học bằng K-Means chỉ trên descriptor của Gallery.
"""

from __future__ import annotations

from src.features.base import BaseFeatureExtractor


class SIFTBoVWExtractor(BaseFeatureExtractor):
    name = "sift_bovw"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def fit(self, images):
        raise NotImplementedError("SIFT+BoVW fit chưa được triển khai")

    def extract(self, image):
        raise NotImplementedError

    def save(self, path):
        raise NotImplementedError

    def load(self, path):
        raise NotImplementedError
