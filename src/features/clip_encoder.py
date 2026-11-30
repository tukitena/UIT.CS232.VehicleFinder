"""CLIP ViT-B/32 image encoder (mục 4.3). Stub: logic chưa triển khai.

Chỉ dùng image encoder pretrained, không fine-tune, không dùng text prompt để xếp hạng.
"""

from __future__ import annotations

from src.features.base import BaseFeatureExtractor


class CLIPExtractor(BaseFeatureExtractor):
    name = "clip"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def extract(self, image):
        raise NotImplementedError("CLIP chưa được triển khai")

    def save(self, path):
        raise NotImplementedError

    def load(self, path):
        raise NotImplementedError
