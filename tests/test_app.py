"""Chạy thử trang Streamlit bằng AppTest. Cần artifacts/*.npz (scripts/build_index.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import search_service as svc

ROOT = Path(__file__).resolve().parents[1]
CFG = svc.load_config()
pytestmark = pytest.mark.skipif(
    not all(svc.index_path(m, CFG).is_file() for m in svc.final_methods(CFG)),
    reason="Chưa build index",
)


def _app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)


def _captions(app: AppTest) -> str:
    return "\n".join(c.value for c in app.caption)


def _gallery_app(image_id: str) -> AppTest:
    app = _app().run()
    app.sidebar.radio[0].set_value("Chọn từ Gallery").run()
    app.sidebar.selectbox[0].set_value(image_id).run()
    return app


def test_upload_mode_waits_for_a_file():
    app = _app().run()
    assert not app.exception and not app.error and app.info


@pytest.mark.parametrize("image_id", ["E001", "E010"])
def test_evaluation_query_matches_saved_results(image_id):
    app = _app().run()
    assert "Chọn từ Evaluation" in app.sidebar.radio[0].options
    app.sidebar.radio[0].set_value("Chọn từ Evaluation").run()
    assert len(app.sidebar.selectbox[0].options) == 10
    app.sidebar.selectbox[0].set_value(image_id).run()
    assert not app.exception and not app.error
    saved = [r for r in svc.read_results(CFG, "evaluation", "retrieval_results")
             if r["query_image_id"] == image_id]
    assert len(saved) == 10
    shown = _captions(app)
    for row in saved:
        assert f"#{row['rank']} · ID {row['result_image_id']} · {float(row['score']):.4f}" in shown
    assert image_id in app.image[0].captions[0]
    marks = "\n".join(m.value for m in app.markdown)
    for method in ("hog", "clip"):
        correct = sum(int(r["is_relevant"]) for r in saved if r["method"] == method)
        assert f"Đúng {correct}/5" in marks


def test_gallery_query_excludes_itself_and_marks_same_class_results():
    app = _gallery_app("021")
    assert not app.exception and not app.error
    shown = _captions(app)
    assert shown.count("#1 · ID") == 2
    assert "· ID 021 ·" not in shown
    marks = "\n".join(m.value for m in app.markdown)
    assert "Đúng 1/5" in marks and "Đúng 4/5" in marks


def test_results_only_display_evaluation():
    app = _app().run()
    assert not app.exception
    tables = app.dataframe
    assert len(tables) == 2  # tổng hợp và từng truy vấn Evaluation
    assert set(tables[0].value["Phương pháp"]) == {"hog", "clip"}
    first_query = tables[1].value[tables[1].value["Truy vấn"] == "Q01"]
    assert set(first_query["ID ảnh truy vấn"]) == {"E001"}
    assert set(first_query["ID ảnh đúng trong Gallery"]) == {"001, 002, 003, 004, 005"}


def test_clip_failure_keeps_hog_working(monkeypatch):
    import streamlit as st

    real = svc.create_extractor

    def broken(method, cfg):
        if method == "clip":
            raise RuntimeError("no checkpoint")
        return real(method, cfg)

    st.cache_resource.clear()
    monkeypatch.setattr(svc, "create_extractor", broken)
    app = _gallery_app("031")
    st.cache_resource.clear()
    assert not app.exception
    assert any("no checkpoint" in e.value for e in app.error)
    assert _captions(app).count("#1 · ID") == 1
