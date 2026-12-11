"""Recompute every tested algorithm's accuracy and effects in one CSV.

Run with `python full_analyze/analyze_all_algorithms.py`.
"""

from analyze import write_reports
from analyze_pipline_none import FIELDS, iter_dataset_summaries


def main():
    rows = []
    for _, dataset_rows in iter_dataset_summaries():
        rows.extend(dataset_rows)
    write_reports((("04_all_algorithm_effects.csv", FIELDS, rows),))


if __name__ == "__main__":
    main()
