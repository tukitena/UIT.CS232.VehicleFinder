"""Interface chung cho các bộ trích xuất đặc trưng (mục 6 của đặc tả).

- HOG, CLIP: fit() là no-op.
- SIFT + BoVW: fit() học từ điển K-Means trên descriptor của Gallery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseFeatureExtractor(ABC):
    name: str = "base"

    def fit(self, images: list) -> "BaseFeatureExtractor":
        """Học tham số từ tập Gallery. Mặc định không làm gì."""
        return self

    @abstractmethod
    def extract(self, image) -> np.ndarray:
        """Trả về vector float32, shape (D,)."""
        raise NotImplementedError

    def extract_batch(self, images: list) -> np.ndarray:
        """Trả về ma trận float32, shape (N, D)."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path) -> "BaseFeatureExtractor":
        raise NotImplementedError
