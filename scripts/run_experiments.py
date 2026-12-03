"""Đánh giá HOG và CLIP trên 10 ảnh Evaluation độc lập ngoài Gallery.

Mỗi truy vấn có 5 ảnh đúng. Không điều chỉnh phương pháp/tham số theo Evaluation.
Trích xuất 50 ảnh Gallery, đo indexing và latency có warm-up, ghi
retrieval_results.csv, metrics.csv, per_query_metrics.csv vào results/evaluation/.

Chạy: uv run python scripts/run_experiments.py
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import evaluate  # noqa: E402
from src.features.clip_encoder import CLIPExtractor  # noqa: E402
from src.features.hog import HOGExtractor  # noqa: E402
from src.retrieval.engine import search  # noqa: E402
from src.search_service import final_methods  # noqa: E402

EXTRACTORS = {"hog": HOGExtractor, "clip": CLIPExtractor}
WARMUP_QUERIES = 2


def load_config() -> dict:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_method(method: str, cfg: dict, gallery: list[dict], queries: list[dict], data_dir: Path, top_k: int):
    extractor = EXTRACTORS[method](cfg["features"][method])
    gallery_paths = [data_dir / row["filename"] for row in gallery]
    gallery_ids = [row["image_id"] for row in gallery]

    t0 = time.perf_counter()
    extractor.fit(gallery_paths)
    features = extractor.extract_batch(gallery_paths)
    index_seconds = time.perf_counter() - t0

    # Warm-up (không tính vào latency).
    for q in queries[:WARMUP_QUERIES]:
        search(extractor.extract(data_dir / q["filename"]), features, gallery_ids, top_k=top_k)

    results: dict[str, list[dict]] = {}
    latencies_ms: list[float] = []
    for q in queries:
        t = time.perf_counter()
        qvec = extractor.extract(data_dir / q["filename"])
        res = search(qvec, features, gallery_ids, top_k=top_k, exclude_id=q["image_id"])
        latencies_ms.append((time.perf_counter() - t) * 1000.0)
        results[q["query_id"]] = res
    return results, latencies_ms, index_seconds, features.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["evaluation"], default="evaluation")
    mode = parser.parse_args().mode
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    cfg = load_config()
    top_k = int(cfg["top_k"])
    data_dir = ROOT / cfg["paths"]["data_dir"]
    meta = read_csv(ROOT / cfg["paths"]["metadata"])
    gallery = sorted([r for r in meta if r["split"] == "gallery"], key=lambda r: r["image_id"])
    by_id = {r["image_id"]: r for r in meta}
    gt_rows = read_csv(ROOT / cfg["paths"][f"{mode}_gt"])
    queries = [{**q, "filename": by_id[q["image_id"]]["filename"]} for q in gt_rows]
    ground_truth = {q["query_id"]: set(q["relevant_ids"].split(";")) for q in gt_rows}
    class_of = {r["image_id"]: r["class_name"] for r in meta}

    assert len(gallery) == 50, f"Gallery phải có 50 ảnh, hiện có {len(gallery)}"
    assert len(queries) == 10, f"{mode} phải có 10 truy vấn, hiện có {len(queries)}"

    out_dir = ROOT / cfg["paths"]["results_dir"] / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    retrieval_rows: list[dict] = []
    metrics_rows: list[dict] = []
    per_query_rows: list[dict] = []
    for method in final_methods(cfg):
        results, lat, index_s, dim = run_method(method, cfg, gallery, queries, data_dir, top_k)
        ev = evaluate(results, ground_truth, k=top_k)
        for q in queries:
            qid = q["query_id"]
            for r in results[qid]:
                retrieval_rows.append({
                    "split": mode, "method": method, "query_id": qid,
                    "query_image_id": q["image_id"], "rank": r["rank"],
                    "result_image_id": r["image_id"], "score": f"{r['score']:.6f}",
                    "is_relevant": int(r["image_id"] in ground_truth[qid]),
                })
            per_query_rows.append({
                "method": method, "query_id": qid, "class_name": q["class_name"],
                "query_image_id": q["image_id"], "relevant_ids": q["relevant_ids"],
                **ev["per_query"][qid],
                "top5_classes": ";".join(class_of[r["image_id"]] for r in results[qid]),
            })
        metrics_rows.append({
            "split": mode, "method": method, "num_queries": ev["num_queries"],
            "feature_dim": dim, **ev["mean"],
            "mean_query_latency_ms": float(np.mean(lat)),
            "index_seconds": index_s,
        })

    _write(out_dir / "retrieval_results.csv", retrieval_rows)
    _write(out_dir / "metrics.csv", metrics_rows)
    _write(out_dir / "per_query_metrics.csv", per_query_rows)

    print(f"Môi trường: Python {platform.python_version()}, {platform.platform()}, {platform.processor()}")
    for m in metrics_rows:
        print(f"{m['method']:>10}: Hit@5={m['hit_at_5']:.4f}  P@5={m['precision_at_5']:.4f}  "
              f"R@5={m['recall_at_5']:.4f}  MRR@5={m['mrr_at_5']:.4f}  "
              f"latency={m['mean_query_latency_ms']:.2f} ms  index={m['index_seconds']:.2f} s  D={m['feature_dim']}")
    print("\nTheo từng truy vấn:")
    for r in per_query_rows:
        print(f"  {r['method']:>10} {r['query_id']} {r['class_name']:>10}: hit={r['hit_at_5']:.0f} "
              f"P={r['precision_at_5']:.2f} RR={r['mrr_at_5']:.2f}  top5=[{r['top5_classes']}]")


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
