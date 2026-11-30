"""Kiểm thử công thức metrics (mục 5.4). Stub."""

import pytest

from src.evaluation import metrics


def test_metrics_are_stub_for_now():
    with pytest.raises(NotImplementedError):
        metrics.hit_at_k(["001"], {"002"}, k=5)
