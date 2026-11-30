"""Cosine similarity (mục 4.4). Stub: logic chưa triển khai."""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2. Raise nếu có vector 0 để không sinh NaN."""
    raise NotImplementedError


def cosine_scores(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """Trả về điểm cosine của query với từng dòng của database."""
    raise NotImplementedError
