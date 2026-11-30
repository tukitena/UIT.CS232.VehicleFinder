"""Retrieval engine dùng chung cho UI và evaluator (mục 6). Stub.

Hàm search() trả về list[{image_id, rank, score}], loại self-match nếu exclude_id được truyền.
"""

from __future__ import annotations

import numpy as np


def search(
    query_feature: np.ndarray,
    database_features: np.ndarray,
    image_ids: list[str],
    top_k: int = 5,
    exclude_id: str | None = None,
) -> list[dict]:
    raise NotImplementedError
