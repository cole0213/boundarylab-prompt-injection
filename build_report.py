"""Build the eight-page report from recorded experiment results inside Docker.

Example server command:
  python /workspace/build_report.py --template /workspace/report_final.md

Requires python-docx 1.2.0. It does not train, predict, install, or render.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


FONT = "Noto Sans CJK KR"
MODELS = ["tfidf_lr", "bert_single", "bert_individual", "bert_paired"]
LABELS = ["TF-IDF + LR", "BERT 단독", "BERT 개별 검색", "BERT 쌍 검색"]


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required result file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def font_run(run, size=None, bold=None, color="000000"):
    run.font.name = FONT
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def set_style_font(style, size, bold=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rpr.get_or_add_rFonts().set(qn("w:eastAsia"), FONT)


def field(paragraph, instruction):
    run = paragraph.add_run()
    start = OxmlElement("w:fldChar")
    start.set(qn("w:fldCharType"), "begin")
    text = OxmlElement("w:instrText")
    text.set(qn("xml:space"), "preserve")
    text.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    display = OxmlElement("w:t")
    display.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (start, text, separate, display, end):
        run._r.append(element)
    font_run(run, 9, color="666666")


def configure_document(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    sec.left_margin, sec.right_margin = Cm(2.0), Cm(2.0)
    sec.header_distance, sec.footer_distance = Cm(.7), Cm(.7)
    styles = doc.styles
    set_style_font(styles["Normal"], 10.2)
    styles["Normal"].paragraph_format.line_spacing = 1.22
    styles["Normal"].paragraph_format.space_after = Pt(6)
    styles["Normal"].paragraph_format.widow_control = True
    set_style_font(styles["Title"], 24, True)
    styles["Title"].paragraph_format.space_after = Pt(15)
    styles["Title"].paragraph_format.line_spacing = 1.15
    set_style_font(styles["Heading 1"], 17, True)
    styles["Heading 1"].paragraph_format.space_before = Pt(0)
    styles["Heading 1"].paragraph_format.space_after = Pt(10)
    set_style_font(styles["Heading 2"], 12.0, True)
    styles["Heading 2"].paragraph_format.space_before = Pt(9)
    styles["Heading 2"].paragraph_format.space_after = Pt(5)
    for name in ("Title", "Heading 1", "Heading 2"):
        styles[name].paragraph_format.keep_with_next = True
        ppr = styles[name].element.find(qn("w:pPr"))
        if ppr is not None:
            border = ppr.find(qn("w:pBdr"))
            if border is not None:
                ppr.remove(border)
    set_style_font(styles["Caption"], 9.0)
    styles["Caption"].paragraph_format.space_before = Pt(3)
    styles["Caption"].paragraph_format.space_after = Pt(7)
    styles["Caption"].paragraph_format.keep_with_next = False
    header = sec.header.paragraphs[0]
    font_run(header.add_run("BoundaryLab  정상 및 프롬프트 인젝션 판별"), 8.5, color="666666")
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(footer, "PAGE")
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)


def metric(summary, split, model, name):
    item = summary[split][model]["metrics"][name]
    mean, std = float(item["mean"]), item.get("std")
    if not 0 <= mean <= 1:
        raise ValueError(f"Metric must be a proportion in [0,1]: {split}/{model}/{name}")
    if std is not None and float(std) < 0:
        raise ValueError("Standard deviations cannot be negative")
    return mean, None if std is None else float(std)


def formatted(summary, split, model, name):
    mean, std = metric(summary, split, model, name)
    if int(summary[split][model]["n_seeds"]) > 1:
        if std is None:
            raise ValueError("Repeated runs require a reported sample standard deviation")
        return f"{mean * 100:.2f} ± {std * 100:.2f}"
    return f"{mean * 100:.2f}"


def shade(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    el = OxmlElement("w:shd")
    el.set(qn("w:fill"), fill)
    props.append(el)


def format_table(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    props = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        for key, value in {"val": "single", "sz": "4", "color": "D9D9D9"}.items():
            el.set(qn("w:" + key), value)
        borders.append(el)
    props.append(borders)
    for index, width in enumerate(widths):
        table.columns[index].width = Cm(width)
    for ri, row in enumerate(table.rows):
        trpr = row._tr.get_or_add_trPr()
        no_split = OxmlElement("w:cantSplit")
        trpr.append(no_split)
        if ri == 0:
            repeat = OxmlElement("w:tblHeader")
            repeat.set(qn("w:val"), "true")
            trpr.append(repeat)
        for ci, cell in enumerate(row.cells):
            cell.width = Cm(widths[ci])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side, value in (("top", 85), ("bottom", 85), ("left", 70), ("right", 70)):
                el = OxmlElement("w:" + side)
                el.set(qn("w:w"), str(value))
                el.set(qn("w:type"), "dxa")
                margins.append(el)
            tcpr.append(margins)
            shade(cell, "17324D" if ri == 0 else ("F3F6F8" if ri % 2 == 0 else "FFFFFF"))
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.08
                for run in paragraph.runs:
                    font_run(run, 8.7, bold=(ri == 0), color="FFFFFF" if ri == 0 else "000000")


def results_table(doc, summary, split):
    if split == "official_test":
        keys = ["f1", "precision", "recall", "fpr", "fnr"]
        headers = ["모델 조건", "인젝션 F1", "정밀도", "재현율", "오탐률", "미탐률"]
        widths = [3.4, 2.7, 2.7, 2.7, 2.7, 2.7]
    else:
        keys = ["pair_accuracy", "fpr", "fnr"]
        headers = ["모델 조건", "쌍 정확도", "정상 오탐률", "인젝션 미탐률"]
        widths = [4.0, 4.3, 4.3, 4.3]
    table = doc.add_table(rows=1, cols=len(headers))
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for name, label in zip(MODELS, LABELS):
        cells = table.add_row().cells
        cells[0].text = label
        for cell, key in zip(cells[1:], keys):
            cell.text = formatted(summary, split, name, key)
    format_table(table, widths)


def add_chart(doc, path):
    if not path.is_file():
        raise FileNotFoundError(f"Required plot is missing: {path}")
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    shape = paragraph.add_run().add_picture(str(path), width=Cm(16.8))
    # Preserve the aspect ratio while leaving room for captions and interpretation.
    if shape.height > Cm(8.3):
        ratio = Cm(8.3) / shape.height
        shape.width = int(shape.width * ratio)
        shape.height = Cm(8.3)


def render_template(doc, source, summary, results_dir):
    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "<!-- PAGE -->":
            doc.add_page_break()
        elif line == "{TABLE_OFFICIAL}":
            results_table(doc, summary, "official_test")
        elif line == "{TABLE_BOUNDARY}":
            results_table(doc, summary, "boundary_all")
        elif line == "{FIGURE_PERFORMANCE}":
            add_chart(doc, results_dir / "performance.png")
        elif line == "{FIGURE_ERRORS}":
            add_chart(doc, results_dir / "error_rates.png")
        elif line.startswith("# "):
            title = line[2:].replace("BERT를 이용한 정상", "BERT를 이용한\n정상")
            doc.add_paragraph(title, "Title")
        elif line.startswith("## "):
            doc.add_paragraph(line[3:], "Heading 1")
        elif line.startswith("### "):
            doc.add_paragraph(line[4:], "Heading 2")
        elif re.match(r"^(표|그림) [12] ", line):
            doc.add_paragraph(line, "Caption")
        elif line.startswith("`") and line.endswith("`"):
            p = doc.add_paragraph(line[1:-1])
            p.paragraph_format.space_after = Pt(5)
            for run in p.runs:
                font_run(run, 9.3)
        else:
            p = doc.add_paragraph(line)
            if re.match(r"^\[\d+\] ", line):
                p.paragraph_format.line_spacing = 1.05
                p.paragraph_format.space_after = Pt(4)
                for run in p.runs:
                    font_run(run, 8.5)


def main():
    if platform.system() != "Linux" or not Path("/.dockerenv").exists():
        raise RuntimeError("Run this report builder only inside the authorized Linux Docker container")
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("report_final.md"))
    parser.add_argument("--results-dir", type=Path, default=Path("/workspace/project/results"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/deliverables/BoundaryLab_결과보고서.docx"))
    args = parser.parse_args()
    summary = load_json(args.results_dir / "summary.json")
    bootstrap = load_json(args.results_dir / "paired_vs_individual_bootstrap.json")
    load_json(args.results_dir / "all_metrics.json")  # Require the detailed evidence alongside summaries.
    for split in ("official_test", "boundary_all"):
        for model in MODELS:
            expected_seeds = [42] if model == "tfidf_lr" else [42, 43, 44]
            if summary[split][model]["seeds"] != expected_seeds:
                raise ValueError(f"Unexpected seed set: {split}/{model}")
    if bootstrap["n_pairs"] != 600 or bootstrap["n_scenarios"] != 50:
        raise ValueError("The report expects 600 pairs and 50 scenarios")
    if bootstrap["draws"] != 2000 or bootstrap["bootstrap_seed"] != 2026:
        raise ValueError("Bootstrap settings differ from the written method")
    if bootstrap["comparison"] != "bert_paired minus bert_individual":
        raise ValueError("Unexpected bootstrap comparison direction")
    variables = {}
    short_names = ["tfidf", "single", "individual", "paired"]
    for model, short in zip(MODELS, short_names):
        variables[short + "_f1"] = f"{metric(summary, 'official_test', model, 'f1')[0] * 100:.2f}"
        variables[short + "_pair"] = f"{metric(summary, 'boundary_all', model, 'pair_accuracy')[0] * 100:.2f}"
        variables[short + "_fpr"] = f"{metric(summary, 'boundary_all', model, 'fpr')[0] * 100:.2f}"
    variables["single_minus_tfidf"] = f"{(metric(summary, 'official_test', 'bert_single', 'f1')[0] - metric(summary, 'official_test', 'tfidf_lr', 'f1')[0]) * 100:.2f}"
    variables["pair_difference"] = f"{float(bootstrap['difference']) * 100:+.2f}"
    variables["ci_low"] = f"{float(bootstrap['ci95'][0]) * 100:.2f}"
    variables["ci_high"] = f"{float(bootstrap['ci95'][1]) * 100:.2f}"
    if not bootstrap["ci95"][0] <= 0 <= bootstrap["ci95"][1]:
        raise ValueError("The written interpretation requires a confidence interval containing zero")
    if not args.template.is_file():
        raise FileNotFoundError(args.template)
    text = args.template.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", value)
    if re.search(r"\{\{[^{}]+\}\}", text):
        raise ValueError("Unresolved numerical placeholders remain")
    if text.count("<!-- PAGE -->") != 7:
        raise ValueError("Expected an eight-page manuscript with seven explicit page breaks")
    doc = Document()
    configure_document(doc)
    render_template(doc, text, summary, args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.core_properties.title = "검색 증강 소형 BERT를 이용한 정상 및 프롬프트 인젝션 판별"
    doc.core_properties.subject = "S-Labs와 Boundary Pairs를 이용한 네 조건 비교"
    doc.core_properties.author = "BoundaryLab"
    doc.core_properties.keywords = "prompt injection, BERT, retrieval, classification"
    doc.save(args.output)
    print(json.dumps({"docx": str(args.output), "planned_pages": 8,
                      "note": "Actual pages require PDF rendering and visual inspection"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
