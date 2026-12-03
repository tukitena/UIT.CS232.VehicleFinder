"""Kiểm thử logic của giao diện: gallery, index, ảnh upload, tìm kiếm."""

from __future__ import annotations

import copy
import io

import numpy as np
import pytest
from PIL import Image

from src import search_service as svc

CFG = svc.load_config()
GALLERY = svc.load_gallery(CFG)


@pytest.fixture(scope="module")
def hog():
    return svc.create_extractor("hog", CFG)


@pytest.fixture(scope="module")
def hog_index(tmp_path_factory, hog):
    """Index HOG tạm, không phụ thuộc artifacts/ sẵn có."""
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["artifacts_dir"] = str(tmp_path_factory.mktemp("artifacts"))
    ids = list(GALLERY)
    features = hog.extract_batch([GALLERY[i]["path"] for i in ids])
    svc.save_index(svc.index_path("hog", cfg), ids, features, cfg["features"]["hog"],
                   svc.manifest_sha256(cfg))
    return cfg, svc.load_method_index("hog", cfg)


def _png(image: Image.Image, **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=kwargs.pop("format", "PNG"), **kwargs)
    return buffer.getvalue()


def test_gallery_has_50_images_in_id_order():
    assert list(GALLERY) == [f"{i:03d}" for i in range(1, 51)]
    assert GALLERY["021"]["class_name"] == "limousine" and GALLERY["021"]["path"].is_file()


def test_ui_uses_configured_methods():
    assert svc.final_methods(CFG) == ["hog", "clip"]


def test_missing_index_tells_how_to_rebuild(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["artifacts_dir"] = str(tmp_path)
    with pytest.raises(svc.IndexUnavailable, match="build_index.py"):
        svc.load_method_index("hog", cfg)


@pytest.mark.parametrize("change", ["config", "manifest", "corrupt"])
def test_stale_or_corrupt_index_is_rejected(hog_index, tmp_path, change):
    cfg, index = hog_index
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["artifacts_dir"] = str(tmp_path)
    path = svc.index_path("hog", cfg)
    config, manifest = cfg["features"]["hog"], svc.manifest_sha256(cfg)
    if change == "corrupt":
        path.write_bytes(b"not an npz")
    else:
        svc.save_index(path, index["image_ids"], index["features"],
                       {**config, "orientations": 12} if change == "config" else config,
                       "old" if change == "manifest" else manifest)
    with pytest.raises(svc.IndexUnavailable, match="build_index.py"):
        svc.load_method_index("hog", cfg)


@pytest.mark.parametrize("data", [b"", b"khong phai anh", b"\x89PNG\r\n\x1a\n123"])
def test_invalid_upload_is_rejected(data):
    with pytest.raises(svc.InvalidImage):
        svc.open_upload(data)


def test_upload_applies_exif_rotation_and_converts_to_rgb():
    exif = Image.Exif()
    exif[0x0112] = 6  # xoay 90 độ khi hiển thị
    rotated = svc.open_upload(_png(Image.new("RGB", (40, 20)), format="JPEG", exif=exif))
    assert rotated.size == (20, 40) and rotated.mode == "RGB"
    assert svc.open_upload(_png(Image.new("RGBA", (8, 8)))).mode == "RGB"


def test_exact_gallery_copy_is_detected_by_sha256():
    assert svc.find_gallery_copy(GALLERY["021"]["path"].read_bytes(), GALLERY) == "021"
    assert svc.find_gallery_copy(_png(Image.new("RGB", (8, 8))), GALLERY) is None


def test_search_gallery_query_excludes_itself(hog, hog_index):
    _, index = hog_index
    results = svc.search_image(hog, index, GALLERY["021"]["path"], exclude_id="021")
    ids = [r["image_id"] for r in results]
    assert len(ids) == 5 == len(set(ids)) and "021" not in ids
    assert "021" == svc.search_image(hog, index, GALLERY["021"]["path"])[0]["image_id"]


def test_search_blank_image_raises_clear_error(hog, hog_index):
    with pytest.raises(svc.InvalidImage), pytest.warns(UserWarning):
        svc.search_image(hog, hog_index[1], Image.new("RGB", (64, 64), "gray"))


def test_saved_metrics_are_read_and_missing_split_is_empty(tmp_path):
    assert [r["method"] for r in svc.read_results(CFG, "evaluation", "metrics")] == ["hog", "clip"]
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["results_dir"] = str(tmp_path)
    assert svc.read_results(cfg, "evaluation", "metrics") == []
