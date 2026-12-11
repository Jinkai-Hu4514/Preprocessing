"""Generate results/table6.pdf with the benchmark comparison."""

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "table6.pdf"
CAPTION = "Table 6. Comparison of CSI sensing benchmarks"
HEADERS = ("Benchmark", "Controlled factors", "Main experimental variables", "Evaluation objectives")
BENCHMARKS = (
    (
        "SenseFi",
        "Datasets, tasks, evaluation protocols",
        "Model architectures, learning strategies",
        "Recognition performance, model complexity, transferability",
    ),
    (
        "CSI-Bench",
        "CSI data, task annotations, data splits",
        "Learning models, task configurations",
        "Sensing performance, cross-environment generalization",
    ),
    (
        "SDP",
        "Signal cleaning, CSI representation, evaluation protocols",
        "CSI configurations, sensing tasks, model architectures",
        "Representation consistency, reproducibility, sensing performance",
    ),
    (
        "PreCSI (Ours)",
        "Data splits, model configurations, training protocols",
        "Preprocessing operators and their combinations",
        "Preprocessing effects, changes in model rankings, failure mechanisms",
    ),
)


def build_table():
    red = HexColor("#A94040")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=HexColor("#191919"),
    )
    heading = ParagraphStyle("Heading", parent=body, textColor=red)
    caption = ParagraphStyle("Caption", parent=heading, fontName="Helvetica-Bold")

    rows = [
        [Paragraph(CAPTION, caption), "", "", ""],
        [Paragraph(value, heading) for value in HEADERS],
    ]
    rows.extend([Paragraph(value, body) for value in values] for values in BENCHMARKS)

    return Table(rows, colWidths=(58, 136, 133, 159), style=TableStyle([
        ("SPAN", (0, 0), (-1, 0)),
        ("VALIGN", (0, 0), (-1, -2), "MIDDLE"),
        ("VALIGN", (0, -1), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [gray, white]),
        ("LINEABOVE", (0, 0), (-1, 1), 1.6, red),
        ("LINEBELOW", (0, 1), (-1, 1), 0.85, red),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, red),
    ]))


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
