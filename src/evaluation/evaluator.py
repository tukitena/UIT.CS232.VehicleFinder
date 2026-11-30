"""Evaluator: nhận kết quả retrieval và ground truth, tính metrics (mục 6). Stub.

Ground truth chỉ đi vào evaluator, không đi vào ranking.
"""

from __future__ import annotations


def evaluate(results_by_query: dict[str, list[dict]], ground_truth: dict[str, set[str]]) -> dict:
    raise NotImplementedError
