"""Evaluator: nhận kết quả retrieval và ground truth, tính metrics trung bình (mục 6).

Ground truth chỉ đi vào evaluator, không đi vào ranking.
"""

from __future__ import annotations

from src.evaluation.metrics import hit_at_k, mrr_at_k, precision_at_k, recall_at_k


def evaluate(
    results_by_query: dict[str, list[dict]],
    ground_truth: dict[str, set[str]],
    k: int = 5,
) -> dict:
    """Trả về {per_query: {qid: {...}}, mean: {hit_at_5, precision_at_5, recall_at_5, mrr_at_5}}."""
    missing = set(ground_truth) - set(results_by_query)
    if missing:
        raise ValueError(f"Thiếu kết quả cho truy vấn: {sorted(missing)}")

    per_query: dict[str, dict] = {}
    for qid, relevant in ground_truth.items():
        ranked = [r["image_id"] for r in sorted(results_by_query[qid], key=lambda r: r["rank"])]
        per_query[qid] = {
            f"hit_at_{k}": hit_at_k(ranked, relevant, k),
            f"precision_at_{k}": precision_at_k(ranked, relevant, k),
            f"recall_at_{k}": recall_at_k(ranked, relevant, k),
            f"mrr_at_{k}": mrr_at_k(ranked, relevant, k),
        }

    n = len(per_query)
    keys = [f"hit_at_{k}", f"precision_at_{k}", f"recall_at_{k}", f"mrr_at_{k}"]
    mean = {key: (sum(m[key] for m in per_query.values()) / n if n else 0.0) for key in keys}
    return {"per_query": per_query, "mean": mean, "num_queries": n}
