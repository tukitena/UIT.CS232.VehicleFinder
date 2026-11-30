"""Hit@5, Precision@5, Recall@5, MRR@5 (mục 5.4). Stub."""

from __future__ import annotations


def hit_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    raise NotImplementedError


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    raise NotImplementedError


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    raise NotImplementedError


def mrr_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    raise NotImplementedError
