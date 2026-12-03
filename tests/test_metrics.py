"""Kiểm thử công thức metrics (mục 5.4) và evaluator."""

import pytest

from src.evaluation import metrics
from src.evaluation.evaluator import evaluate

RANKED = ["010", "002", "011", "003", "020"]
RELEVANT = {"002", "003", "004", "005"}


def test_hit_at_k():
    assert metrics.hit_at_k(RANKED, RELEVANT) == 1.0
    assert metrics.hit_at_k(["010", "011"], RELEVANT) == 0.0


def test_precision_and_recall_at_k():
    assert metrics.precision_at_k(RANKED, RELEVANT) == pytest.approx(2 / 5)
    assert metrics.recall_at_k(RANKED, RELEVANT) == pytest.approx(2 / 4)


def test_mrr_at_k_uses_first_relevant_rank():
    assert metrics.mrr_at_k(RANKED, RELEVANT) == pytest.approx(1 / 2)
    assert metrics.mrr_at_k(["x"] * 5 + ["002"], RELEVANT) == 0.0  # ngoài Top-5


def test_recall_with_empty_ground_truth_raises():
    with pytest.raises(ValueError):
        metrics.recall_at_k(RANKED, set())


def test_evaluate_means_over_queries():
    results = {
        "Q1": [{"image_id": i, "rank": r + 1, "score": 0.0} for r, i in enumerate(RANKED)],
        "Q2": [{"image_id": "999", "rank": 1, "score": 0.0}],
    }
    out = evaluate(results, {"Q1": RELEVANT, "Q2": {"001"}})
    assert out["num_queries"] == 2
    assert out["mean"]["hit_at_5"] == pytest.approx(0.5)
    assert out["mean"]["mrr_at_5"] == pytest.approx(0.25)


def test_evaluate_missing_query_raises():
    with pytest.raises(ValueError):
        evaluate({}, {"Q1": {"001"}})
