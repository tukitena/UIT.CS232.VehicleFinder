"""Kiểm thử retrieval: cosine, vector 0, ID không trùng, loại self-match, tie-break. Stub."""

import pytest

from src.retrieval import engine


def test_search_is_stub_for_now():
    with pytest.raises(NotImplementedError):
        engine.search(None, None, [])
