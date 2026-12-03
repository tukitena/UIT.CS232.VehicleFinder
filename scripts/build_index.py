"""Offline: trích xuất vector Gallery cho hai phương pháp cuối cùng, lưu artifacts/*.npz.

Phương pháp lấy từ danh sách methods trong config.
Mỗi file <method>_features.npz gồm image_ids, features (float32), config extractor và
SHA-256 của data/metadata.csv.

Chạy: uv run python scripts/build_index.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiments import EXTRACTORS, load_config, read_csv  # noqa: E402
from src.search_service import final_methods  # noqa: E402
from src.retrieval.index import save_index  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    data_dir = ROOT / cfg["paths"]["data_dir"]
    metadata = ROOT / cfg["paths"]["metadata"]
    manifest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    gallery = sorted([r for r in read_csv(metadata) if r["split"] == "gallery"],
                     key=lambda r: r["image_id"])
    assert len(gallery) == 50, f"Gallery phải có 50 ảnh, hiện có {len(gallery)}"
    paths = [data_dir / r["filename"] for r in gallery]

    for method in final_methods(cfg):
        extractor = EXTRACTORS[method](cfg["features"][method])
        features = extractor.fit(paths).extract_batch(paths)
        out = ROOT / cfg["paths"]["artifacts_dir"] / f"{method}_features.npz"
        save_index(out, [r["image_id"] for r in gallery], features, cfg["features"][method], manifest)
        print(f"{method}: {features.shape} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
