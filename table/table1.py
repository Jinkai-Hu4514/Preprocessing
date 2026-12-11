"""Generate results/table1.pdf from the dataset statistics CSV with ReportLab."""

import csv
from html import escape
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "dataset_properties" / "dataset_properties.csv"
OUTPUT = HERE / "results" / "table1.pdf"
DATASETS = {"elderAL": "ElderAL", "widar": "Widar3.0", "xrf55": "XRF55", "gait": "Gait"}
DATASET_TASK_LABELS = {
    "elderAL": "Activity recognition /\naction ID",
    "widar": "Gesture recognition /\ngesture type",
    "xrf55": "Activity recognition /\naction ID",
    "gait": "User identification /\nuser ID",
}
DATASET_REFERENCES = {
    "elderAL": ("Li et al, IEEE DataPort 2025", "10.21227/656t-a531"),
    "widar": ("Zheng et al, ACM MobiSys 2019", "10.21227/7ZNF-QP86"),
    "xrf55": ("Wang et al, IMWUT 2024", "10.1145/3643543"),
    "gait": ("Zhang et al, WASA 2020", "10.1007/978-3-030-59016-1_60"),
}
HARDWARE_OVERRIDES = {"elderAL": "ZTE AX3000 Wi-Fi 6"}
SAMPLING_RATE_OVERRIDES = {
    "elderAL": "Non-uniform Sampling",
    "widar": "1000 Hz",
    "gait": "1000 Hz",
}
CAPTION = "Table 1. Wi-Fi CSI dataset characteristics"
SEED_PREFIX = "test_samples_seed_"

DISPLAY_VALUES = {
    "1 TX (TX0) x 3 RX used by reader": "1 Tx antenna (Tx0) × 3 Rx antennas",
    "1 TX x 3 RX": "1 Tx antenna × 3 Rx antennas (1 receiver)",
    "3 receivers x 3 antennas": "1 Tx antenna × 9 Rx antennas (3 receivers, 3 each)",
    "amplitude": "Real-valued",
    "complex": "Complex-valued",
    "real": "Real-valued",
    "GroupShuffleSplit by position": "Position",
    "GroupShuffleSplit by track and receiver": "Track × receiver",
    "GroupShuffleSplit by position, orientation and receiver": "Position × orientation ×\nreceiver",
    "Fixed repetition split (train 1-12, validation 13-16, test 17-20)": "Repetition",
}


def dataset_values(row):
    rate = row["nominal_sampling_hz"]
    seeds = sorted(
        int(field.removeprefix(SEED_PREFIX))
        for field, value in row.items()
        if field.startswith(SEED_PREFIX) and value not in ("", "N/A")
    )
    values = (
        HARDWARE_OVERRIDES.get(row["dataset"], row["hardware"]),
        SAMPLING_RATE_OVERRIDES.get(row["dataset"], f"{rate} Hz" if rate != "N/A" else rate),
        row["subcarriers"],
        row["csi_channels"],
        row["antenna_layout"],
        row["csi_representation"],
        f"{int(row['benchmark_samples']):,}",
        DATASET_TASK_LABELS[row["dataset"]],
        row["classes"],
        f"{float(row['uniform_guess_accuracy']):.2%}",
        ", ".join(map(str, seeds)) or "N/A",
        row["split_method"],
    )
    return [DISPLAY_VALUES.get(value, value) for value in values]


def build_table():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        datasets = {row["dataset"]: row for row in csv.DictReader(stream)}

    labels = (
        "Hardware", "Sampling rate", "Subcarriers", "CSI channels", "Antenna configuration",
        "Signal representation", "Total samples", "Task / label", "Classes", "Random-guess accuracy",
        "Random seeds", "Split grouping",
    )
    columns = [dataset_values(datasets[name]) for name in DATASETS]

    red = HexColor("#A94040")
    gray = HexColor("#EBEBED")
    body = ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=HexColor("#191919"),
    )
    reference = ParagraphStyle("Reference", parent=body, fontSize=6.5, leading=9.5)
    heading = ParagraphStyle("Heading", parent=body, textColor=red)
    caption = ParagraphStyle("Caption", parent=heading, fontName="Helvetica-Bold")

    rows = [[Paragraph(CAPTION, caption), "", "", "", ""]]
    rows.append([Paragraph(value, heading) for value in ("Property", *DATASETS.values())])
    sources = [Paragraph("Original source", body)]
    source_links = []
    for column, name in enumerate(DATASETS, start=1):
        citation, doi = DATASET_REFERENCES[name]
        sources.append(Paragraph(
            f'{escape(citation)}<br/>DOI: <font color="black">{escape(doi)}</font>',
            reference,
        ))
        cell = (column, 2)
        source_links.append(("HREF", cell, cell, f"https://doi.org/{doi}"))
    rows.append(sources)
    for values in zip(labels, *columns, strict=True):
        rows.append([Paragraph(escape(value).replace("\n", "<br/>"), body) for value in values])

    return Table(rows, colWidths=(93, 91, 102, 85, 115), style=TableStyle([
        ("SPAN", (0, 0), (-1, 0)),
        ("VALIGN", (0, 0), (-1, -2), "MIDDLE"),
        ("VALIGN", (0, 2), (-1, 2), "TOP"),
        ("VALIGN", (0, -1), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (1, 2), (-1, 2), 2.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [gray, white]),
        ("LINEABOVE", (0, 0), (-1, 1), 1.6, red),
        ("LINEBELOW", (0, 1), (-1, 1), 0.85, red),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, red),
        *source_links,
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
