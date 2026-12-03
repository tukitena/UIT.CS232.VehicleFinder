"""Cosine similarity (mục 4.4)."""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 theo dòng (hoặc vector 1D). Vector 0 giữ nguyên là 0, không sinh NaN."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (arr / safe).astype(np.float32, copy=False)


def cosine_scores(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """Điểm cosine của query (D,) với từng dòng database (N, D).

    Vector 0 (ở query hoặc database) cho điểm 0 thay vì NaN.
    """
    q = l2_normalize(np.asarray(query).reshape(-1))
    db = l2_normalize(np.asarray(database))
    if db.ndim != 2 or db.shape[1] != q.shape[0]:
        raise ValueError(f"Shape không khớp: query {q.shape}, database {db.shape}")
    return (db @ q).astype(np.float32, copy=False)
