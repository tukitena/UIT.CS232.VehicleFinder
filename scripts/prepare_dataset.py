"""Tạo bộ con 50 Gallery + 10 Evaluation độc lập từ CBSC.

Nguồn: https://huggingface.co/datasets/kitrofimov/cbsc, ghim theo REVISION bên dưới.
Chỉ tải các ảnh ứng viên cần thiết, không tải toàn bộ bộ gốc.

Quy trình:
1. Lấy cây file của đúng revision qua API Hugging Face (lưu data/raw/tree.json).
2. Bỏ file có "(copy" trong tên, bỏ định dạng không đọc được (.avif, .ashx),
   bỏ trùng nội dung theo SHA-256 (LFS oid).
3. Với mỗi lớp, xáo trộn bằng seed 42 rồi tải lần lượt ứng viên, mở ảnh,
   loại ảnh quá nhỏ hoặc gần trùng (dHash) với ảnh đã chọn, cho đến khi đủ 5 ảnh Gallery.
4. Chọn thêm 1 ảnh/lớp cho Evaluation với seed 43, loại ảnh đã dùng và gần trùng Gallery.
5. Ghi ảnh JPEG vào data/gallery, data/evaluation, metadata.csv và ground truth Evaluation.

Chạy: uv run python scripts/prepare_dataset.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GALLERY_DIR = ROOT / "data" / "gallery"
EVAL_DIR = ROOT / "data" / "evaluation"
DATA_DIR = ROOT / "data"

REPO = "kitrofimov/cbsc"
REVISION = "256ee233a8e4ed296ed15ae7a8a8972bb45f45f1"
SEED = 42
PER_CLASS_GALLERY = 5
MIN_SIDE = 200
DHASH_MIN_DISTANCE = 6  # trên thang 64 bit; nhỏ hơn ngưỡng này được coi là gần trùng

# Thứ tự lớp theo đặc tả mục 3.1
CLASSES = ["SUV", "bus", "cabriolet", "hatchback", "limousine",
           "pickup", "sedan", "sports", "truck", "van"]
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def fetch_tree() -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / "tree.json"
    if not cache.exists():
        url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true"
        with urllib.request.urlopen(url) as resp:
            cache.write_bytes(resp.read())
    return json.loads(cache.read_text(encoding="utf-8"))


def candidate_pool(tree: list[dict]) -> dict[str, list[dict]]:
    """Ứng viên hợp lệ theo lớp, đã bỏ copy, định dạng lạ và trùng SHA-256."""
    seen_hashes: set[str] = set()
    pool: dict[str, list[dict]] = {c: [] for c in CLASSES}
    for entry in sorted(tree, key=lambda t: t["path"]):
        if entry["type"] != "file":
            continue
        path = entry["path"]
        cls = path.split("/")[0]
        if cls not in pool or "(copy" in path or not path.lower().endswith(IMAGE_EXT):
            continue
        sha = entry.get("lfs", {}).get("oid")
        if not sha or sha in seen_hashes:
            continue
        seen_hashes.add(sha)
        pool[cls].append({"path": path, "sha256": sha, "size": entry["size"]})
    return pool


def download(path: str) -> Path:
    local = RAW_DIR / path
    if local.exists():
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    quoted = urllib.parse.quote(path)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quoted}"
    with urllib.request.urlopen(url) as resp:
        local.write_bytes(resp.read())
    return local


def dhash(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.LANCZOS)
    px = gray.tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (1 if px[y * 9 + x] > px[y * 9 + x + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def select(pool: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Trả về 5 ảnh Gallery mỗi lớp."""
    rng = random.Random(SEED)
    chosen: dict[str, list[dict]] = {}
    accepted_hashes: list[int] = []
    for cls in CLASSES:
        candidates = pool[cls][:]
        rng.shuffle(candidates)
        picked: list[dict] = []
        for cand in candidates:
            if len(picked) == PER_CLASS_GALLERY:
                break
            local = download(cand["path"])
            try:
                with Image.open(local) as im:
                    im.load()
                    if min(im.size) < MIN_SIDE:
                        continue
                    h = dhash(im)
            except OSError:
                continue
            if any(hamming(h, other) < DHASH_MIN_DISTANCE for other in accepted_hashes):
                continue
            accepted_hashes.append(h)
            cand["local"] = local
            picked.append(cand)
        if len(picked) < PER_CLASS_GALLERY:
            raise RuntimeError(f"Không đủ ảnh hợp lệ cho lớp {cls}: {len(picked)}")
        chosen[cls] = picked
        print(f"{cls}: chon {len(picked)} anh")
    return chosen


def save_jpeg(src: Path, dst: Path) -> str:
    with Image.open(src) as im:
        im.convert("RGB").save(dst, "JPEG", quality=95)
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def select_evaluation(pool: dict[str, list[dict]], chosen: dict[str, list[dict]]) -> dict[str, dict]:
    """Seed riêng; loại trùng nguồn, nội dung và gần trùng với Gallery."""
    rng = random.Random(SEED + 1)
    used_paths = {c["path"] for picks in chosen.values() for c in picks}
    used_sha = {c["sha256"] for picks in chosen.values() for c in picks}
    accepted_hashes = []
    for picks in chosen.values():
        for cand in picks:
            with Image.open(cand["local"]) as image:
                accepted_hashes.append(dhash(image))
    evaluation = {}
    for cls in CLASSES:
        candidates = pool[cls][:]
        rng.shuffle(candidates)
        for cand in candidates:
            if cand["path"] in used_paths or cand["sha256"] in used_sha:
                continue
            local = download(cand["path"])
            if hashlib.sha256(local.read_bytes()).hexdigest() != cand["sha256"]:
                raise RuntimeError(f"SHA-256 không khớp nguồn: {cand['path']}")
            try:
                with Image.open(local) as image:
                    image.load()
                    if min(image.size) < MIN_SIDE:
                        continue
                    h = dhash(image)
            except OSError:
                continue
            if any(hamming(h, other) < DHASH_MIN_DISTANCE for other in accepted_hashes):
                continue
            accepted_hashes.append(h)
            used_paths.add(cand["path"])
            used_sha.add(cand["sha256"])
            evaluation[cls] = {**cand, "local": local}
            break
        else:
            raise RuntimeError(f"Không đủ ảnh Evaluation độc lập cho lớp {cls}")
    return evaluation


def write_outputs(chosen: dict[str, list[dict]], evaluation: dict[str, dict]) -> None:
    for d in (GALLERY_DIR, EVAL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    meta_rows: list[dict] = []
    gallery_ids_by_class: dict[str, list[str]] = {}

    for i, cls in enumerate(CLASSES):
        picks = chosen[cls]
        gallery_ids = [f"{i * PER_CLASS_GALLERY + k + 1:03d}" for k in range(PER_CLASS_GALLERY)]
        gallery_ids_by_class[cls] = gallery_ids

        for image_id, cand in zip(gallery_ids, picks[:PER_CLASS_GALLERY]):
            dst = GALLERY_DIR / f"{image_id}.jpg"
            sha = save_jpeg(cand["local"], dst)
            meta_rows.append(_meta(image_id, f"gallery/{image_id}.jpg", "gallery", cls, cand, sha))

    eval_rows: list[dict] = []
    for i, cls in enumerate(CLASSES):
        ids = gallery_ids_by_class[cls]
        image_id = f"E{i + 1:03d}"
        cand = evaluation[cls]
        sha = save_jpeg(cand["local"], EVAL_DIR / f"{image_id}.jpg")
        meta_rows.append(_meta(image_id, f"evaluation/{image_id}.jpg", "evaluation", cls, cand, sha))
        eval_rows.append({"query_id": f"Q{i + 1:02d}", "image_id": image_id, "class_name": cls,
                          "relevant_ids": ";".join(ids)})

    _write_csv(DATA_DIR / "metadata.csv", meta_rows,
               ["image_id", "filename", "split", "class_name", "original_filename",
                "source", "viewpoint", "sha256"])
    _write_csv(DATA_DIR / "evaluation_ground_truth.csv", eval_rows,
               ["query_id", "image_id", "class_name", "relevant_ids"])


def _meta(image_id, filename, split, cls, cand, sha) -> dict:
    return {
        "image_id": image_id,
        "filename": filename,
        "split": split,
        "class_name": cls,
        "original_filename": cand["path"],
        "source": f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/"
                  f"{urllib.parse.quote(cand['path'])}",
        "viewpoint": "unknown",
        "sha256": sha,
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    tree = fetch_tree()
    pool = candidate_pool(tree)
    print({c: len(v) for c, v in pool.items()})
    chosen = select(pool)
    evaluation = select_evaluation(pool, chosen)
    write_outputs(chosen, evaluation)
    print("Xong: data/gallery (50), data/evaluation (10), metadata.csv, ground truth.")
    print("Tai ve: data/raw/ (da gitignore).")


if __name__ == "__main__":
    main()
