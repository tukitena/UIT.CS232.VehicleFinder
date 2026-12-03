"""Retrieval engine dùng chung cho UI và evaluator (mục 6).

search() trả về list[{image_id, rank, score}], xếp theo score giảm dần, bằng điểm thì
ID tăng dần; loại self-match nếu exclude_id được truyền.
"""

from __future__ import annotations

import numpy as np

from src.retrieval.similarity import cosine_scores


def search(
    query_feature: np.ndarray,
    database_features: np.ndarray,
    image_ids: list[str],
    top_k: int = 5,
    exclude_id: str | None = None,
) -> list[dict]:
    if database_features is None or query_feature is None:
        raise ValueError("query_feature và database_features không được None.")
    ids = [str(i) for i in image_ids]
    if len(ids) != len(database_features):
        raise ValueError("Số image_ids phải bằng số vector trong database.")
    if len(set(ids)) != len(ids):
        raise ValueError("image_ids phải là duy nhất.")

    scores = cosine_scores(query_feature, database_features)
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))

    results: list[dict] = []
    for i in order:
        if exclude_id is not None and ids[i] == str(exclude_id):
            continue
        results.append({"image_id": ids[i], "rank": len(results) + 1, "score": float(scores[i])})
        if len(results) == top_k:
            break
    return results
