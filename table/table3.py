"""Generate results/table3.pdf from the model comparison table."""

from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


OUTPUT = Path(__file__).resolve().parent / "results" / "table3.pdf"
CAPTION = "Table 3"
HEADERS = ("Model", "Original Task", "Architecture", "Reference")
MODELS = (
    ("CSIModel", "General-purpose Wi-Fi sensing", "Transformer-based", "Zhang et al. (2026)"),
    ("MLPModel", "Pattern learning", "MLP-based", "Rumelhart et al. (1986)"),
    ("CNN1DModel", "ECG classification", "CNN-based", "Kiranyaz et al. (2016)"),
    ("CNN2DModel", "Handwritten digit recognition", "CNN-based", "LeCun et al. (1998)"),
    ("ResNet1D", "Time-series classification", "CNN-based", "Wang et al. (2017)"),
    ("ResNet2D", "Image classification and object detection", "CNN-based", "He et al. (2016)"),
    (
        "LSTMModel", "Learning long-term dependencies in sequences",
        "RNN-based", "Hochreiter et al. (1997)",
    ),
    ("BiLSTMAttention", "Human activity recognition", "RNN-based", "Chen et al. (2019)"),
    ("EfficientNetCSI", "Image classification", "CNN-based", "Tan and Le (2019)"),
    ("VisionTransformerCSI", "Image classification", "Transformer-based", "Dosovitskiy et al. (2021)"),
    ("MambaCSI", "Sequence modeling", "SSM-based", "Gu and Dao (2024)"),
    ("GraphNeuralCSI", "Semi-supervised node classification", "GNN-based", "Kipf and Welling (2017)"),
    ("EI", "Cross-domain human activity recognition", "CNN-based", "Jiang et al. (2018)"),
    ("THAT", "Human activity recognition", "Transformer-based", "Li et al. (2021)"),
    ("CSITime", "Human activity recognition", "CNN-based", "Yadav et al. (2022)"),
    ("FewSense", "Cross-domain activity recognition", "CNN-based", "Yin et al. (2024)"),
    (
        "WiFlexFormer", "Human activity and gesture recognition",
        "Transformer-based", "Strohmayer et al. (2024)",
    ),
    ("PA_CSI", "Human activity recognition", "CNN-based", "Quy et al. (2025)"),
    ("AttentionGRU", "Human activity recognition", "RNN-based", "Kang et al. (2025)"),
)


def build_table():
    red = HexColor("#A94040")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=HexColor("#191919"),
    )
    heading = ParagraphStyle("Heading", parent=body, textColor=red)
    caption = ParagraphStyle("Caption", parent=heading, fontName="Helvetica-Bold")

    rows = [[Paragraph(CAPTION, caption), "", "", ""]]
    rows.append([Paragraph(value, heading) for value in HEADERS])
    rows.extend([Paragraph(escape(value), body) for value in row] for row in MODELS)

    # Match table1.py's total table width of 486 pt.
    return Table(rows, colWidths=(89, 189, 89, 119), style=TableStyle([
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
