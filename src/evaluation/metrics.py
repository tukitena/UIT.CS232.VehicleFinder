"""Hit@K, Precision@K, Recall@K, MRR@K cho một truy vấn (mục 5.4)."""

from __future__ import annotations


def _hits(ranked_ids: list[str], relevant_ids: set[str], k: int) -> list[bool]:
    return [rid in relevant_ids for rid in ranked_ids[:k]]


def hit_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    return 1.0 if any(_hits(ranked_ids, relevant_ids, k)) else 0.0


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    return sum(_hits(ranked_ids, relevant_ids, k)) / float(k)


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if not relevant_ids:
        raise ValueError("relevant_ids rỗng: Recall không xác định.")
    return sum(_hits(ranked_ids, relevant_ids, k)) / float(len(relevant_ids))


def mrr_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    for rank, hit in enumerate(_hits(ranked_ids, relevant_ids, k), start=1):
        if hit:
            return 1.0 / rank
    return 0.0
