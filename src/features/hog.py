"""HOG extractor (mục 4.1). Stub: logic chưa triển khai."""

from __future__ import annotations

from src.features.base import BaseFeatureExtractor


class HOGExtractor(BaseFeatureExtractor):
    name = "hog"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def extract(self, image):
        raise NotImplementedError("HOG chưa được triển khai")

    def save(self, path):
        raise NotImplementedError

    def load(self, path):
        raise NotImplementedError
