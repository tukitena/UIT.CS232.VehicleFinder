"""Lưu/đọc index đặc trưng Gallery dạng .npz, không dùng pickle (doc/04 mục 4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _validate(image_ids: list[str], features: np.ndarray) -> None:
    if features.ndim != 2 or len(image_ids) != len(features):
        raise ValueError(f"features phải có shape (N, D) với N = {len(image_ids)}: {features.shape}")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("image_ids phải là duy nhất.")


def save_index(path: Path, image_ids: list[str], features: np.ndarray, config: dict,
               manifest_sha256: str) -> None:
    ids = [str(i) for i in image_ids]
    matrix = np.asarray(features, dtype=np.float32)
    _validate(ids, matrix)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, image_ids=np.array(ids, dtype=str), features=matrix,
             config=np.array(json.dumps(config)), manifest_sha256=np.array(manifest_sha256))


def load_index(path: Path) -> dict:
    """Trả về {image_ids, features, config, manifest_sha256}."""
    with np.load(path, allow_pickle=False) as data:
        index = {
            "image_ids": [str(i) for i in data["image_ids"]],
            "features": data["features"],
            "config": json.loads(str(data["config"])),
            "manifest_sha256": str(data["manifest_sha256"]),
        }
    _validate(index["image_ids"], index["features"])
    return index
