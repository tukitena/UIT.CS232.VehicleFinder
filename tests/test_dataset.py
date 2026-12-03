"""Kiểm tra tính độc lập và ground truth của tập Evaluation được phân phối."""

import csv
import hashlib
from pathlib import Path

from PIL import Image

from scripts.prepare_dataset import DHASH_MIN_DISTANCE, dhash, hamming

ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_is_independent_and_has_all_relevant_gallery_ids():
    with (ROOT / "data/metadata.csv").open(encoding="utf-8", newline="") as f:
        metadata = list(csv.DictReader(f))
    with (ROOT / "data/evaluation_ground_truth.csv").open(encoding="utf-8", newline="") as f:
        queries = list(csv.DictReader(f))
    by_id = {row["image_id"]: row for row in metadata}
    evaluation = [row for row in metadata if row["split"] == "evaluation"]
    other = [row for row in metadata if row["split"] != "evaluation"]
    assert len(evaluation) == len(queries) == 10
    assert len(by_id) == len(metadata) == 60
    assert {r["split"] for r in metadata} == {"gallery", "evaluation"}
    assert {q["image_id"] for q in queries} == {r["image_id"] for r in evaluation}
    assert len({q["query_id"] for q in queries}) == 10
    assert len({q["class_name"] for q in queries}) == 10
    assert len({r["original_filename"] for r in metadata}) == 60
    assert len({r["sha256"] for r in metadata}) == 60
    hashes = {}
    for row in metadata:
        path = ROOT / "data" / row["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with Image.open(path) as image:
            hashes[row["image_id"]] = dhash(image)
    for query in queries:
        row = by_id[query["image_id"]]
        assert row["split"] == "evaluation"
        assert row["class_name"] == query["class_name"]
        expected = {r["image_id"] for r in other
                    if r["split"] == "gallery" and r["class_name"] == query["class_name"]}
        assert len(expected) == 5
        assert set(query["relevant_ids"].split(";")) == expected
        assert all(hamming(hashes[row["image_id"]], hashes[r["image_id"]]) >= DHASH_MIN_DISTANCE
                   for r in metadata if r["image_id"] != row["image_id"])
