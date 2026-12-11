"""Generate results/table4.pdf from the preprocessing comparison table."""

from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


OUTPUT = Path(__file__).resolve().parent / "results" / "table4.pdf"
CAPTION = "Table 4"
HEADERS = (
    "Dataset / Model", "Denoising", "Outlier Handling",
    "Phase Calibration", "Normalization", "Interpolation",
)
ROWS = (
    ("Elder / CSITime", "82.91%", "3.33%", "—", "5.95%", "1.35%"),
    ("Elder / ResNet2D", "68.93%", "5.85%", "—", "16.04%", "0.10%"),
    ("Gait / MLP", "0.89%", "<0.01%", "92.15%", "0.87%", "0.46%"),
    ("Gait / WiFlexFormer", "1.30%", "<0.01%", "84.45%", "0.08%", "1.72%"),
    ("Widar 3.0 / MLP", "24.55%", "<0.01%", "66.95%", "0.29%", "0.19%"),
    ("Widar 3.0 / ResNet1D", "20.64%", "0.02%", "68.46%", "0.82%", "0.30%"),
    ("XRF55 / ResNet1D", "99.46%", "0.01%", "—", "0.13%", "0.02%"),
    ("XRF55 / THAT", "98.95%", "<0.01%", "—", "0.02%", "0.02%"),
)


def build_table():
    red = HexColor("#A94040")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=HexColor("#191919"),
    )
    heading = ParagraphStyle("Heading", parent=body, textColor=red)
    caption = ParagraphStyle("Caption", parent=heading, fontName="Helvetica-Bold")

    rows = [[Paragraph(CAPTION, caption)] + [""] * (len(HEADERS) - 1)]
    rows.append([Paragraph(value, heading) for value in HEADERS])
    rows.extend([Paragraph(escape(value), body) for value in row] for row in ROWS)

    # Match table1.py's total table width of 486 pt.
    return Table(rows, colWidths=(126, 72, 72, 72, 72, 72), style=TableStyle([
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
