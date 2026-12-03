"""Sinh báo cáo HTML có ảnh nhúng từ kết quả Evaluation đã lưu, không chạy mô hình.

Chạy: uv run python scripts/generate_evaluation_report.py
Mở results/evaluation/report.html bằng trình duyệt; có thể in thành PDF.
"""

from __future__ import annotations

import argparse
import base64
import csv
from functools import lru_cache
import hashlib
from html import escape
import io
import math
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluator import evaluate  # noqa: E402

METHODS = {"hog": "HOG", "clip": "CLIP ViT-B/32"}
METRICS = {"hit_at_5": "Hit@5", "precision_at_5": "Precision@5",
           "recall_at_5": "Recall@5", "mrr_at_5": "MRR@5"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_results(data_dir: Path, results_dir: Path) -> tuple:
    """Kiểm tra dữ liệu trước khi trình bày; không tin cờ is_relevant một cách độc lập."""
    metadata = read_csv(data_dir / "metadata.csv")
    by_id = {r["image_id"]: r for r in metadata}
    gallery = {r["image_id"] for r in metadata if r["split"] == "gallery"}
    queries = read_csv(data_dir / "evaluation_ground_truth.csv")
    by_query = {q["query_id"]: q for q in queries}
    if len(by_id) != len(metadata) or len(gallery) != 50 or len(by_query) != len(queries):
        raise ValueError("Metadata/ground truth phải có ID duy nhất, 50 ảnh Gallery và 10 query.")
    if len(queries) != 10 or len({q["image_id"] for q in queries}) != 10:
        raise ValueError("Cần đúng 10 ảnh query Evaluation khác nhau.")
    ground_truth = {}
    for q in queries:
        row = by_id.get(q["image_id"])
        if row is None or row["split"] != "evaluation" or row["class_name"] != q["class_name"]:
            raise ValueError(f"Ảnh Evaluation không khớp metadata: {q['query_id']}")
        relevant = set(q["relevant_ids"].split(";"))
        expected = {i for i in gallery if by_id[i]["class_name"] == q["class_name"]}
        if relevant != expected or len(relevant) != 5:
            raise ValueError(f"Ground truth phải gồm 5 ảnh Gallery cùng lớp: {q['query_id']}")
        ground_truth[q["query_id"]] = relevant

    ranked = {m: {qid: [] for qid in by_query} for m in METHODS}
    for r in read_csv(results_dir / "retrieval_results.csv"):
        method, qid, image_id = r["method"], r["query_id"], r["result_image_id"]
        if r["split"] != "evaluation" or method not in METHODS or qid not in by_query:
            raise ValueError("Kết quả chứa split, phương pháp hoặc query không hợp lệ.")
        if r["query_image_id"] != by_query[qid]["image_id"] or image_id not in gallery:
            raise ValueError(f"ID ảnh kết quả không khớp ground truth: {method}/{qid}")
        relevant = image_id in ground_truth[qid]
        if r["is_relevant"] != str(int(relevant)):
            raise ValueError(f"Cờ is_relevant không khớp ground truth: {method}/{qid}")
        score = float(r["score"])
        if not math.isfinite(score):
            raise ValueError(f"Điểm cosine không hợp lệ: {method}/{qid}")
        ranked[method][qid].append({"image_id": image_id, "rank": int(r["rank"]),
                                    "score": score, "relevant": relevant})

    evaluated = {}
    for method in METHODS:
        for qid, rows in ranked[method].items():
            rows.sort(key=lambda r: r["rank"])
            if [r["rank"] for r in rows] != [1, 2, 3, 4, 5] or len({r["image_id"] for r in rows}) != 5:
                raise ValueError(f"Phải có đủ 5 thứ hạng và 5 ID khác nhau: {method}/{qid}")
        evaluated[method] = evaluate(ranked[method], ground_truth)

    saved_metrics = read_csv(results_dir / "metrics.csv")
    if len(saved_metrics) != 2 or {r["method"] for r in saved_metrics} != set(METHODS):
        raise ValueError("metrics.csv phải có một hàng cho mỗi phương pháp.")
    for r in saved_metrics:
        if r["split"] != "evaluation" or int(r["num_queries"]) != 10:
            raise ValueError("metrics.csv không thuộc tập Evaluation 10 query.")
        for key in METRICS:
            if not math.isclose(float(r[key]), evaluated[r["method"]]["mean"][key], abs_tol=1e-6):
                raise ValueError(f"metrics.csv đã cũ hoặc không khớp kết quả: {r['method']}/{key}")
    return by_id, sorted(queries, key=lambda q: q["query_id"]), ranked, evaluated, saved_metrics


CSS = """
:root{color-scheme:light;--ink:#172c3c;--muted:#526678;--line:#dbe3e9;--green:#176b49;--red:#a73035}
*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:var(--ink);font:15px/1.5 'Segoe UI',Arial,sans-serif}
main{max-width:1240px;margin:auto;padding:36px 24px}h1{font-size:34px;line-height:1.15;margin:8px 0 14px}
h2{font-size:23px;margin:0 0 12px}h3{font-size:16px;margin:0}.eyebrow{font-size:12px;letter-spacing:2px;font-weight:700;color:var(--green)}
p{margin:8px 0 14px}.muted,small{color:var(--muted)}a{color:#155a8c}.intro,.overview,.query{background:white;border:1px solid var(--line);border-radius:14px;padding:24px;margin-bottom:24px}
.facts{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0 0}.facts span{background:#eef4f8;padding:8px 14px;border-radius:8px}
.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0 24px}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#eef4f8;font-weight:600}
.summary td:nth-child(n+4){white-space:nowrap}.analysis{background:#fff8e8;border-left:4px solid #c48a24;padding:16px 20px;margin-top:22px}.analysis p:last-child{margin-bottom:0}
.query-head{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap}.query-head small{font-size:13px}
.image-row{display:grid;grid-template-columns:150px repeat(5,minmax(0,1fr));gap:10px;margin:16px 0;align-items:start}
figure{margin:0;min-width:0}img{display:block;width:100%;height:120px;object-fit:contain;background:#f3f6f8;border-radius:7px}figcaption{font-size:12px;line-height:1.5;margin-top:5px;overflow-wrap:anywhere}
.query-image img{border:2px solid #376485}.truth img{border:1px solid #a8c9ba}.correct img{border:2px solid var(--green)}.incorrect img{border:2px solid var(--red)}
.correct .status{color:var(--green)}.incorrect .status{color:var(--red)}.status{font-weight:700}.method{padding-top:7px;font-size:13px}.method strong{font-size:16px}.method p{margin:5px 0}.ground-label{font-size:13px;color:var(--muted)}
.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px}.legend .yes{color:var(--green)}.legend .no{color:var(--red)}footer{font-size:12px;color:var(--muted);text-align:center;padding:12px}
@media(max-width:850px){main{padding:16px 10px}.intro,.overview,.query{padding:16px}.image-row{grid-template-columns:105px repeat(5,minmax(105px,1fr));overflow-x:auto;padding-bottom:8px}h1{font-size:27px}}
@media print{@page{size:A4 landscape;margin:12mm}body{background:white;font-size:11px;print-color-adjust:exact;-webkit-print-color-adjust:exact}main{max-width:none;padding:0}.intro,.overview,.query{border:0;border-radius:0;padding:0;margin:0 0 15px}.query{break-before:page;break-inside:avoid}.overview{break-before:page}h1{font-size:29px}h2{font-size:20px}table{font-size:11px}th,td{padding:7px 8px}.image-row{grid-template-columns:130px repeat(5,minmax(0,1fr));gap:9px;overflow:visible}img{height:115px}.analysis{break-inside:avoid}a{color:inherit;text-decoration:none}footer{display:none}}
"""


def generate_report(data_dir: Path, results_dir: Path, output: Path) -> Path:
    by_id, queries, ranked, evaluated, saved_metrics = load_results(data_dir, results_dir)

    @lru_cache(maxsize=None)
    def image_src(image_id: str) -> str:
        row = by_id[image_id]
        path = (data_dir / row["filename"]).resolve()
        if not path.is_relative_to(data_dir.resolve()):
            raise ValueError(f"Đường dẫn ảnh nằm ngoài data: {image_id}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Ảnh đã đổi, SHA-256 không khớp metadata: {image_id}")
        with Image.open(path) as im:
            thumbnail = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (400, 280))
            buffer = io.BytesIO()
            thumbnail.save(buffer, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def figure(image_id: str, kind: str, result: dict | None = None) -> str:
        label = f"ID {image_id} · {by_id[image_id]['class_name']}"
        detail = escape(label)
        if result is not None:
            status = "✓ Đúng" if result["relevant"] else "✗ Sai"
            detail = (f"<strong>#{result['rank']} · {detail}</strong><br>"
                      f"Cosine {result['score']:.4f}<br><span class='status'>{status}</span>")
        return (f'<figure class="{kind}"><img src="{image_src(image_id)}" alt="{escape(label)}">'
                f'<figcaption>{detail}</figcaption></figure>')

    def count(method: str, qid: str) -> int:
        return sum(r["relevant"] for r in ranked[method][qid])

    parts = ['<!doctype html><html lang="vi"><head><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width,initial-scale=1">'
             f'<title>VehicleFinder — Kết quả Evaluation</title><style>{CSS}</style></head><body><main>',
             '<header class="intro"><div class="eyebrow">VEHICLEFINDER · CS232</div>'
             '<h1>Đánh giá tìm kiếm ảnh phương tiện</h1>'
             '<p>So sánh HOG và CLIP ViT-B/32 trên 10 ảnh Evaluation độc lập ngoài Gallery. '
             'Ảnh phù hợp là ảnh Gallery cùng lớp phương tiện.</p>'
             '<div class="facts"><span><strong>50</strong> ảnh Gallery</span>'
             '<span><strong>10</strong> truy vấn · 10 lớp</span>'
             '<span><strong>5</strong> ảnh đúng / truy vấn</span><span>Cosine · Top-5</span></div>'
             '<h2 style="margin-top:24px">Kết quả tổng hợp</h2><div class="table-scroll"><table>'
             '<thead><tr><th>Phương pháp</th>' + ''.join(f'<th>{label}</th>' for label in METRICS.values()) +
             '<th>Latency (ms)</th></tr></thead><tbody>']
    for row in sorted(saved_metrics, key=lambda r: list(METHODS).index(r["method"])):
        parts.append(f'<tr><td>{METHODS[row["method"]]}</td>' +
                     ''.join(f'<td>{evaluated[row["method"]]["mean"][key]:.3f}</td>' for key in METRICS) +
                     f'<td>{float(row["mean_query_latency_ms"]):.1f}</td></tr>')
    parts.append('</tbody></table></div><p class="muted">Hit@5: tỷ lệ query có ít nhất một ảnh đúng. '
                 'Precision@5: tỷ lệ ảnh đúng trong Top-5. Mỗi query có 5 ảnh đúng nên Recall@5 bằng Precision@5. '
                 'MRR@5 xét vị trí ảnh đúng đầu tiên. Latency theo lần chạy đã lưu, không gồm tải checkpoint.</p>'
                 '<p class="muted">Không so sánh trực tiếp điểm cosine của HOG với CLIP như xác suất đúng. '
                 'Báo cáo đọc kết quả đã lưu; không chạy lại mô hình.</p></header>')

    parts.append('<div class="overview"><h2>Bảng 10 truy vấn</h2>'
                 '<p>Nhấn ID truy vấn để xem ảnh và hai hàng kết quả chi tiết.</p>'
                 '<div class="table-scroll"><table class="summary"><thead><tr>'
                 '<th>Truy vấn / ảnh</th><th>Lớp</th><th>ID ảnh phù hợp trong Gallery</th>'
                 '<th>HOG · đúng/5</th><th>CLIP · đúng/5</th></tr></thead><tbody>')
    for q in queries:
        qid = q["query_id"]
        parts.append(f'<tr><td><a href="#{escape(qid)}">{escape(qid)} / {escape(q["image_id"])}</a></td>'
                     f'<td>{escape(q["class_name"])}</td><td>{escape(q["relevant_ids"])}</td>'
                     f'<td>{count("hog", qid)}/5</td><td>{count("clip", qid)}/5</td></tr>')
    parts.append('</tbody></table></div>')

    # Select the weakest CLIP query, then the weakest HOG result; no fixed statistics.
    weak = min(queries, key=lambda q: (count("clip", q["query_id"]), count("hog", q["query_id"]), q["query_id"]))
    qid = weak["query_id"]
    hog_count, clip_count = count("hog", qid), count("clip", qid)
    parts.append('<aside class="analysis"><h3>Nhận xét ngắn — trường hợp xử lý chưa tốt</h3>')
    if hog_count == clip_count == 5:
        parts.append('<p>Tập kết quả hiện tại chưa có query nào trả về ảnh sai trong Top-5. '
                     'Chỉ 10 query chưa đủ để khẳng định khả năng tổng quát hóa.</p>')
    else:
        wrong_classes = list(dict.fromkeys(by_id[r["image_id"]]["class_name"]
                             for r in ranked["clip"][qid] if not r["relevant"]))
        wrong_text = (f' Các ảnh sai của CLIP thuộc các lớp {escape(", ".join(wrong_classes))}.'
                      if wrong_classes else '')
        parts.append(f'<p><strong><a href="#{escape(qid)}">{escape(qid)} — {escape(weak["class_name"])}'
                     f' ({escape(weak["image_id"])})</a>: HOG: {hog_count}/5; CLIP: {clip_count}/5.</strong> '
                     f'HOG trả về {5 - hog_count} ảnh sai, CLIP trả về {5 - clip_count} ảnh sai trong Top-5.'
                     f'{wrong_text} '
                     'Hit@5 = 1 chỉ có nghĩa tìm thấy ít nhất một ảnh đúng, không đảm bảo toàn bộ Top-5 phù hợp. '
                     'Vì vậy cần xem thêm Precision@5 và ảnh kết quả để đánh giá chất lượng.</p>')
        # Qualitative observations apply only to the exact image reviewed, not a replacement query.
        if by_id[weak["image_id"]]["sha256"] == "c16caa1c68daec455b4d622d364724edd656288f0f494a3afd7458c03f580e77":
            parts.append(
                '<p><strong>Vì sao ảnh này khó?</strong> E003 chụp xe mui trần từ góc cao chéo xuống, '
                'thấy nhiều ca-pô, kính chắn gió và nội thất; phần lớn ảnh cabriolet trong Gallery '
                'được chụp thấp hoặc ngang, có bố cục thân xe khác rõ rệt. '
                '<strong>Với HOG</strong>, chuyển ảnh sang grayscale, cắt vuông giữa và resize về '
                '128 × 128 làm biểu diễn phụ thuộc vào vị trí các đường biên trong khung. '
                'Chênh lệch góc nhìn có thể khiến gradient của ca-pô, kính và nội thất lấn át '
                'đặc điểm thân xe mui trần, dẫn đến các kết quả sai như van và sedan. '
                '<strong>Với CLIP</strong>, các lớp cabriolet, sedan và hatchback đều mang nhiều '
                'đặc điểm chung của xe du lịch; embedding có thể ưu tiên hình dáng tổng thể hơn '
                'dấu hiệu mui mở trong góc nhìn này. CLIP vẫn tìm được ảnh đúng ở hạng đầu, '
                'nhưng bốn ảnh còn lại sai lớp. Đây là giải thích khả dĩ dựa trên ảnh và kết quả, '
                'chưa phải nguyên nhân đã được xác nhận bằng thí nghiệm kiểm soát.</p>')
    parts.append('</aside><p class="muted">Mẫu chỉ có 10 query; không suy rộng kết quả ra mọi ảnh phương tiện.</p></div>')

    for q in queries:
        qid = q["query_id"]
        parts.append(f'<section class="query" id="{escape(qid)}" data-query="{escape(qid)}">'
                     f'<div class="query-head"><h2>{escape(qid)} · {escape(q["class_name"])}</h2>'
                     f'<small>Ảnh Evaluation: {escape(q["image_id"])} · 5 ảnh Gallery phù hợp</small></div>'
                     '<div class="legend"><span class="yes">✓ Đúng: cùng lớp / thuộc ground truth</span>'
                     '<span class="no">✗ Sai: ngoài ground truth</span></div>'
                     '<p class="ground-label">Ảnh truy vấn ở cột đầu; 5 ảnh tiếp theo là toàn bộ ảnh phù hợp.</p>'
                     '<div class="image-row">' + figure(q["image_id"], "query-image") +
                     ''.join(figure(i, "truth") for i in q["relevant_ids"].split(";")) + '</div>')
        for method, label in METHODS.items():
            metrics = evaluated[method]["per_query"][qid]
            parts.append(f'<div class="image-row" data-query-id="{escape(qid)}" data-method="{method}">'
                         f'<div class="method"><strong>{label}</strong><p>{count(method, qid)}/5 ảnh đúng</p>'
                         f'<p>Hit@5: {metrics["hit_at_5"]:.0f}<br>Precision@5: {metrics["precision_at_5"]:.2f}'
                         f'<br>Recall@5: {metrics["recall_at_5"]:.2f}<br>MRR@5: {metrics["mrr_at_5"]:.2f}</p></div>' +
                         ''.join(figure(r["image_id"], "correct" if r["relevant"] else "incorrect", r)
                                 for r in ranked[method][qid]) + '</div>')
        parts.append('</section>')
    parts.append('<footer>VehicleFinder · Nguồn: metadata.csv, evaluation_ground_truth.csv, '
                 'retrieval_results.csv và metrics.csv. Ảnh được nhúng để xem offline. '
                 'Có thể dùng chức năng In của trình duyệt để lưu PDF ngang A4.</footer></main></body></html>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(parts), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation/report.html")
    args = parser.parse_args()
    try:
        output = generate_report(args.data_dir, args.results_dir, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot generate evaluation report: {exc}\n")
    print(f"Report: {output.resolve()}")


if __name__ == "__main__":
    main()
