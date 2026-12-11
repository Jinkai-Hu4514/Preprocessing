"""Generate results/table5.pdf from the full-test algorithm effects CSV."""

import csv
from collections import defaultdict
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "full_analyze" / "results" / "analyze" / "02_algorithm_effects.csv"
OUTPUT = HERE / "results" / "table5.pdf"
CAPTION = "Table 5. Marginal test accuracy by preprocessing algorithm"
NOTE = "Paired values follow the model order shown in each row. Differences are in percentage points (pp)."

DATASETS = (
    ("Elder", "ElderAL", "Denoising", ("CSITime", "ResNet2D")),
    ("XRF55", "XRF55", "Denoising", ("ResNet1D", "THAT")),
    ("Widar 3.0", "Widar3.0", "Phase calibration", ("MLP", "ResNet1D")),
    ("Gait", "Gait", "Phase calibration", ("MLP", "WiFlexFormer")),
)
MODEL_LABELS = {"MLP": "MLPModel"}
HEADERS = (
    "Model", "Algorithm", "Marginal mean", "Overall mean",
    "vs. overall mean (pp)", "None baseline", "vs. none (pp)",
)
METRICS = (
    ("mean_accuracy_pct", ".2f", "%"),
    ("category_mean_accuracy_pct", ".2f", "%"),
    ("effect_vs_category_mean_pp", "+.2f", ""),
    ("raw_mean_accuracy_pct", ".2f", "%"),
    ("effect_vs_raw_pp", "+.2f", ""),
)


def read_results():
    groups = defaultdict(dict)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[row["dataset"], row["preprocessing"]]
            scores = group.setdefault(row["algorithm"], {})
            model = row["model"]
            if model in scores:
                raise ValueError(f"Duplicate result for {row['dataset']} / {row['algorithm']} / {model}")
            scores[model] = row
    return dict(groups)


def paired_values(scores, models):
    ordered_scores = [scores[model] for model in models]
    return [
        "/".join(format(float(score[field]), precision) + suffix for score in ordered_scores)
        for field, precision, suffix in METRICS
    ]


def build_table():
    results = read_results()
    red = HexColor("#A94040")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=9, leading=12.5, textColor=HexColor("#191919"),
    )
    numeric = ParagraphStyle("Numeric", parent=body, alignment=TA_RIGHT)
    heading = ParagraphStyle("Heading", parent=body, textColor=black)
    numeric_heading = ParagraphStyle("NumericHeading", parent=heading, alignment=TA_RIGHT)
    caption = ParagraphStyle(
        "Caption", parent=body, fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=red,
    )
    note = ParagraphStyle("Note", parent=body, fontSize=8.5)

    def spanning_row(text, style):
        return [Paragraph(escape(text), style)] + [""] * (len(HEADERS) - 1)

    rows = [
        spanning_row(CAPTION, caption),
        [
            Paragraph(text, heading if index < 2 else numeric_heading)
            for index, text in enumerate(HEADERS)
        ],
    ]
    style = [
        ("SPAN", (0, 0), (-1, 0)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LINEABOVE", (0, 0), (-1, 0), 1.6, red),
        ("LINEABOVE", (0, 1), (-1, 1), 1.6, red),
        ("LINEBELOW", (0, 1), (-1, 1), 0.85, red),
    ]

    for dataset, name, stage, models in DATASETS:
        section = len(rows)
        model_label = "/".join(MODEL_LABELS.get(model, model) for model in models)
        rows.append(spanning_row(name, caption))
        for algorithm, scores in results[dataset, stage].items():
            rows.append([
                Paragraph(escape(model_label), body),
                Paragraph(escape(algorithm), body),
                *(Paragraph(escape(value), numeric) for value in paired_values(scores, models)),
            ])
        style.extend([
            ("SPAN", (0, section), (-1, section)),
            ("TOPPADDING", (0, section), (-1, section), 6),
            ("ROWBACKGROUNDS", (0, section + 1), (-1, len(rows) - 1), [gray, white]),
        ])

    last_data_row = len(rows) - 1
    rows.append(spanning_row(NOTE, note))
    style.extend([
        ("LINEBELOW", (0, last_data_row), (-1, last_data_row), 0.85, red),
        ("SPAN", (0, -1), (-1, -1)),
    ])
    return Table(rows, colWidths=(110, 68, 71, 71, 92, 71, 61), style=TableStyle(style))


def main():
    table = build_table()
    width, height = table.wrap(0, 0)
    horizontal_margin = 12
    vertical_margin = 18
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    page_size = (width + 2 * horizontal_margin, height + 2 * vertical_margin)
    pdf = Canvas(str(OUTPUT), pagesize=page_size)
    pdf.setTitle(CAPTION)
    table.drawOn(pdf, horizontal_margin, vertical_margin)
    pdf.save()
    print(OUTPUT)


if __name__ == "__main__":
    main()
