"""Kiểm thử lưu/đọc index .npz và chế độ Evaluation (loại self-match)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.retrieval.index import load_index, save_index

IDS = ["001", "002"]
FEATURES = np.eye(2, 3, dtype=np.float32)


def test_index_roundtrip_without_pickle(tmp_path: Path):
    path = tmp_path / "x_features.npz"
    save_index(path, IDS, FEATURES, {"a": 1}, "abc")
    index = load_index(path)  # load_index dùng allow_pickle=False
    assert index["image_ids"] == IDS
    assert index["features"].dtype == np.float32
    np.testing.assert_array_equal(index["features"], FEATURES)
    assert index["config"] == {"a": 1} and index["manifest_sha256"] == "abc"


@pytest.mark.parametrize("ids, features", [(["001"], FEATURES), (["001", "001"], FEATURES),
                                           (IDS, FEATURES[0])])
def test_index_rejects_inconsistent_data(tmp_path: Path, ids, features):
    with pytest.raises(ValueError):
        save_index(tmp_path / "x.npz", ids, features, {}, "abc")


def test_run_method_excludes_query_from_its_own_results():
    from scripts import run_experiments as exp

    cfg = exp.load_config()
    data_dir = exp.ROOT / cfg["paths"]["data_dir"]
    gallery = [{"image_id": f"{i:03d}", "filename": f"gallery/{i:03d}.jpg"} for i in range(1, 8)]
    queries = [{"query_id": "Q01", **gallery[0]}]
    results, *_ = exp.run_method("hog", cfg, gallery, queries, data_dir, top_k=5)
    ids = [r["image_id"] for r in results["Q01"]]
    assert "001" not in ids and len(ids) == 5


def test_evaluation_uses_same_methods_as_ui():
    from scripts import run_experiments as exp
    from src import search_service as svc

    cfg = exp.load_config()
    assert set(exp.EXTRACTORS) == set(svc.final_methods(cfg)) == {"hog", "clip"}
