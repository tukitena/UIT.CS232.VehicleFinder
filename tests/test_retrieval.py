"""Kiểm thử retrieval: cosine, vector 0, ID không trùng, loại self-match, tie-break."""

import numpy as np
import pytest

from src.retrieval import engine
from src.retrieval.similarity import cosine_scores, l2_normalize

DB = np.array([[1, 0], [0, 1], [1, 1], [2, 0], [-1, 0]], dtype=np.float32)
IDS = ["001", "002", "003", "004", "005"]


def test_cosine_scores_and_zero_vector():
    scores = cosine_scores(np.array([1, 0]), DB)
    assert scores.dtype == np.float32
    np.testing.assert_allclose(scores, [1, 0, np.sqrt(0.5), 1, -1], atol=1e-6)
    zero = cosine_scores(np.zeros(2), DB)
    assert not np.isnan(zero).any() and np.all(zero == 0)
    assert np.all(l2_normalize(np.zeros((2, 3))) == 0)


def test_search_rank_tie_break_and_top_k():
    res = engine.search(np.array([1, 0]), DB, IDS, top_k=3)
    assert [r["image_id"] for r in res] == ["001", "004", "003"]  # 001/004 bằng điểm -> ID tăng dần
    assert [r["rank"] for r in res] == [1, 2, 3]


def test_search_excludes_self_match():
    res = engine.search(np.array([1, 0]), DB, IDS, top_k=5, exclude_id="001")
    ids = [r["image_id"] for r in res]
    assert "001" not in ids and len(ids) == 4 and len(set(ids)) == len(ids)


def test_search_rejects_duplicate_ids_and_shape_mismatch():
    with pytest.raises(ValueError):
        engine.search(np.array([1, 0]), DB, ["001"] * 5)
    with pytest.raises(ValueError):
        engine.search(np.array([1, 0, 0]), DB, IDS)
