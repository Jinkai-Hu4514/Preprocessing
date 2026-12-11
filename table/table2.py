"""Generate results/table2.pdf from the preset and algorithm settings."""

from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


OUTPUT = Path(__file__).resolve().parent / "results" / "table2.pdf"
CAPTION = "Table 2. Preset pipelines and algorithm combinations"
PRESET_COLUMNS = (
    "Preset name", "Denoising", "Outlier Handling", "Phase Calibration",
    "Normalization", "Interpolation",
)
PRESETS = (
    (
        "High_quality", "Butterworth\n(order=5, cutoff=0.30)", "—",
        "STC (degree=1)", "Z-score\n(axis=time, ddof=0)", "—",
    ),
    (
        "Fast", "Savitzky-Golay\n(window=7, degree=3)", "—",
        "Linear (degree=1)", "Min-max\n(range=[0, 1])", "—",
    ),
    (
        "Robust", "Wavelet (db4,\nmax. level=2, VisuShrink)", "—",
        "Robust\n(max. frames=50)", "Z-score\n(axis=time, ddof=0)", "—",
    ),
    (
        "Gesture_recognition", "Butterworth\n(order=4, cutoff=0.25)", "—",
        "STC (degree=1)", "Z-score\n(axis=time, ddof=0)", "Cubic (target_k=30)",
    ),
    (
        "Activity_detection", "Savitzky-Golay\n(window=11, degree=3)", "—",
        "Polynomial (degree=2)", "Z-score\n(axis=time, ddof=0)", "—",
    ),
    (
        "Localization", "Wavelet (db4,\nmax. level=2, VisuShrink)", "—",
        "Robust\n(max. frames=50)", "Z-score\n(axis=time, ddof=0)", "Cubic (target_k=64)",
    ),
)
ALGORITHMS = (
    (
        "Denoising", "Butterworth\n(order=5, cutoff=0.30)", "Hampel\n(window_size=5)",
        "Wavelet (db4, max. level=2, VisuShrink)",
        "Bandpass (order=4,\nlow_freq=0.5Hz, high_freq=50Hz, fs=1000Hz)",
        "Savitzky-Golay\n(window=11, degree=3)",
    ),
    (
        "Outlier Handling", "IQR (multiplier=1.5, Q1-1.5×IQR, Q3+1.5×IQR)",
        "Z-score\n(factor=1.5, mean±1.5×std)", "—", "—", "—",
    ),
    (
        "Phase Calibration", "Linear (degree=1)", "Polynomial (degree=3)",
        "STC (degree=1)", "Robust (max. frames=50)", "—",
    ),
    (
        "Normalization", "Z-score\n(axis=time, ddof=0,\nstd threshold=1e-10)",
        "Min-max (axis=time, range=[0, 1])", "—", "—", "—",
    ),
    (
        "Interpolation", "Linear (target_K=30)", "Cubic (target_K=30)",
        "Nearest (target_K=30)",
        "Decimate\n(target_K=64: Elder\ntarget_K=15: XRF55, Widar 3.0, Gait)", "—",
    ),
)


def build_table():
    red = HexColor("#A94040")
    light_red = HexColor("#CC8C8C")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=HexColor("#191919"),
    )
    column_heading = ParagraphStyle("ColumnHeading", parent=body, textColor=black)
    caption = ParagraphStyle("Caption", parent=body, fontName="Helvetica-Bold", textColor=red)

    def title_row(text):
        return [Paragraph(text, caption)] + [""] * (len(PRESET_COLUMNS) - 1)

    def body_rows(data):
        return [
            [Paragraph(escape(value).replace("\n", "<br/>"), body) for value in row]
            for row in data
        ]

    rows = [title_row(CAPTION), title_row("Preset Pipelines")]
    rows.append([Paragraph(value, column_heading) for value in PRESET_COLUMNS])
    rows.extend(body_rows(PRESETS))
    algorithm_header = len(rows)
    rows.append(title_row("All Algorithm Combinations"))
    rows.extend(body_rows(ALGORITHMS))

    # Match table1.py's 486 pt table width.
    return Table(rows, colWidths=(78, 95, 68, 71, 97, 77), style=TableStyle([
        ("SPAN", (0, 0), (-1, 0)),
        ("SPAN", (0, 1), (-1, 1)),
        ("SPAN", (0, algorithm_header), (-1, algorithm_header)),
        ("VALIGN", (0, 0), (-1, -2), "MIDDLE"),
        ("VALIGN", (0, -1), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 2), (-1, algorithm_header - 1), [gray, white]),
        ("ROWBACKGROUNDS", (0, algorithm_header + 1), (-1, -1), [gray, white]),
        ("LINEABOVE", (0, 0), (-1, 1), 1.6, red),
        ("LINEBELOW", (0, 1), (-1, 1), 0.85, red),
        ("LINEABOVE", (0, algorithm_header), (-1, algorithm_header), 1.6, light_red),
        ("LINEBELOW", (0, algorithm_header), (-1, algorithm_header), 0.85, red),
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
