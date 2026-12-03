"""Verify the standalone report and prevent misleading joins or incomplete rankings."""

import csv
from html.parser import HTMLParser
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.queries = []
        self.result_rows = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section" and "data-query" in attrs:
            self.queries.append(attrs["data-query"])
        if "data-method" in attrs:
            self.result_rows.append((attrs["data-query-id"], attrs["data-method"]))
        if tag == "img":
            self.images.append(attrs)


def test_report_has_all_queries_and_offline_images(tmp_path):
    from scripts.generate_evaluation_report import generate_report

    output = tmp_path / "report.html"
    assert generate_report(ROOT / "data", ROOT / "results/evaluation", output) == output
    html = output.read_text(encoding="utf-8")
    parser = ReportParser()
    parser.feed(html)
    assert parser.queries == [f"Q{i:02d}" for i in range(1, 11)]
    assert set(parser.result_rows) == {(f"Q{i:02d}", m) for i in range(1, 11) for m in ("hog", "clip")}
    # Each query: query image + 5 ground truth images + 10 ranked results.
    assert len(parser.images) == 160
    assert all(img["src"].startswith("data:image/jpeg;base64,") and img["alt"] for img in parser.images)
    assert "E003" in html and "011;012;013;014;015" in html
    assert 'href="#Q03"' in html
    assert "HOG: 0/5" in html and "CLIP: 1/5" in html
    assert "Hit@5 = 1" in html
    assert "<script" not in html and "@media print" in html


@pytest.mark.parametrize("damage", ["missing_rank", "wrong_relevance", "wrong_query_image", "stale_metrics"])
def test_inconsistent_results_are_rejected(tmp_path, damage):
    from scripts.generate_evaluation_report import generate_report

    results_dir = tmp_path / "results"
    shutil.copytree(ROOT / "results/evaluation", results_dir,
                    ignore=shutil.ignore_patterns("*.html"))
    path = results_dir / ("metrics.csv" if damage == "stale_metrics" else "retrieval_results.csv")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if damage == "missing_rank":
        rows.pop(0)
    elif damage == "wrong_relevance":
        rows[0]["is_relevant"] = "1"
    elif damage == "wrong_query_image":
        rows[0]["query_image_id"] = "E010"
    else:
        rows[0]["hit_at_5"] = "0.9"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "invalid.html"
    with pytest.raises(ValueError):
        generate_report(ROOT / "data", results_dir, output)
    assert not output.exists()


def test_report_escapes_class_labels(tmp_path):
    from scripts.generate_evaluation_report import generate_report

    data_dir = tmp_path / "data"
    shutil.copytree(ROOT / "data", data_dir, ignore=shutil.ignore_patterns("raw"))
    for name in ("metadata.csv", "evaluation_ground_truth.csv"):
        path = data_dir / name
        path.write_text(path.read_text(encoding="utf-8").replace("SUV", "SUV & <test>"), encoding="utf-8")
    output = tmp_path / "report.html"
    generate_report(data_dir, ROOT / "results/evaluation", output)
    html = output.read_text(encoding="utf-8")
    assert "SUV &amp; &lt;test&gt;" in html
    assert "SUV & <test>" not in html
