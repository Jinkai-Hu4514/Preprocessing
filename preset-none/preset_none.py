"""Compare six preprocessing presets against Raw, using paired seeds.

Place this file in <project_root>/preset-none/preset_none.py.
Run: python preset-none/preset_none.py
Only the standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path

SEEDS = (42, 727, 914)
# Two-sided 95% Student's t critical value, df = 3 - 1.
T_CRITICAL = 4.302652729696142

DATASETS = {
    "elder": ("test_elder", {"lstmmodel", "graphneuralcsi", "visiontransformercsi"}),
    "xrf55": ("test_xrf55", {"cnn2dmodel", "efficientnetcsi", "visiontransformercsi", "mambacsi"}),
    "gait": ("test_gait", {"cnn2dmodel", "efficientnetcsi", "visiontransformercsi", "mambacsi", "graphneuralcsi"}),
    "widar": ("test_widar3.0", {"cnn2dmodel", "efficientnetcsi", "visiontransformercsi", "mambacsi", "graphneuralcsi"}),
}

FIELDS = [
    "model", "preset", "n_pairs", "raw_mean_acc_pct", "preset_mean_acc_pct",
    "delta_acc_pp", *(f"delta_seed{s}_pp" for s in SEEDS),
    "ci95_lower_pp", "ci95_upper_pp", "status", "notes",
]


def model_key(name: str) -> str:
    # Case-insensitive, also handles underscores and hyphens.
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_summary(dataset_dir: Path, kind: str, seed: int) -> Path:
    folder = dataset_dir / f"{kind}_test" / f"result{seed}"
    candidates = sorted(p for p in folder.glob("*.csv")
                        if p.name.lower().endswith(f"_{kind}_summary.csv"))
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one *_{kind}_summary.csv in {folder}; found {candidates}")
    return candidates[0]


def read_summary(path: Path, seed: int, kind: str, excluded: set[str]):
    """Read a summary, retaining failed runs so they cannot vanish silently."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"model", "test_acc"} | ({"preset"} if kind == "preset" else set())
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns {required - set(reader.fieldnames or [])} in {path}")
        for line, row in enumerate(reader, 2):
            model = (row.get("model") or "").strip()
            key = model_key(model)
            if not key:
                raise ValueError(f"Empty model at {path}:{line}")
            if key in excluded:
                continue
            reported_seed = (row.get("seed") or "").strip()
            if reported_seed and reported_seed != str(seed):
                raise ValueError(f"Seed mismatch at {path}:{line}: {reported_seed} != {seed}")
            preset = (row.get("preset") or "").strip().lower() if kind == "preset" else "raw"
            if not preset:
                raise ValueError(f"Empty preset at {path}:{line}")
            run_key = (key, preset)
            if run_key in rows:
                raise ValueError(f"Duplicate model/preset at {path}:{line}: {run_key}")
            status = (row.get("status") or "").strip().lower()
            issue = ""
            acc = None
            if status and status not in {"ok", "success", "completed"}:
                issue = f"status={status}"
            else:
                try:
                    acc = float(row.get("test_acc") or "")
                except (ValueError, TypeError):
                    issue = "missing/invalid test_acc"
                if acc is not None and (not math.isfinite(acc) or not 0 <= acc <= 1):
                    issue = "test_acc outside [0,1] or non-finite"
                    acc = None
            rows[run_key] = {
                "model": model, "acc": acc, "issue": issue,
                "split_digest": (row.get("split_digest") or "").strip(),
            }
    return rows


def compare_pair(raw, preset):
    if raw is None or preset is None:
        return None, "missing Raw or Preset row"
    if raw["issue"] or preset["issue"]:
        return None, f"Raw={raw['issue'] or 'ok'}; Preset={preset['issue'] or 'ok'}"
    # Split digests are optional, but mismatches must not be treated as pairs.
    if raw["split_digest"] and preset["split_digest"] and raw["split_digest"] != preset["split_digest"]:
        return None, "Raw/Preset split_digest mismatch"
    return (raw["acc"], preset["acc"]), ""


def process_dataset(root: Path, output: Path, dataset: str, folder: str, excluded: set[str]):
    raw_by_seed, preset_by_seed = {}, {}
    models, presets = {}, set()
    for seed in SEEDS:
        raw_by_seed[seed] = read_summary(find_summary(root / folder, "raw", seed), seed, "raw", excluded)
        preset_by_seed[seed] = read_summary(find_summary(root / folder, "preset", seed), seed, "preset", excluded)
        for (key, preset), row in preset_by_seed[seed].items():
            models.setdefault(key, row["model"])
            presets.add(preset)
        for (key, _), row in raw_by_seed[seed].items():
            models[key] = row["model"]  # Prefer the Raw summary's model spelling.
    if len(presets) != 6:
        raise ValueError(f"{dataset}: expected six preset names, found {sorted(presets)}")
    if not models:
        raise ValueError(f"{dataset}: no eligible models found")

    records = []
    for key, name in sorted(models.items()):
        for preset in sorted(presets):
            pairs, issues = {}, []
            for seed in SEEDS:
                raw = raw_by_seed[seed].get((key, "raw"))
                processed = preset_by_seed[seed].get((key, preset))
                pair, issue = compare_pair(raw, processed)
                if issue:
                    issues.append(f"seed {seed}: {issue}")
                else:
                    pairs[seed] = pair
            deltas = {s: 100 * (p - r) for s, (r, p) in pairs.items()}
            record = {"model": name, "preset": preset, "n_pairs": len(pairs),
                      "status": "ok" if len(pairs) == len(SEEDS) else "incomplete",
                      "notes": " | ".join(issues)}
            for seed, delta in deltas.items():
                record[f"delta_seed{seed}_pp"] = f"{delta:.6f}"
            # Do not compute the three-seed mean or CI using a different number of seeds.
            if len(pairs) == len(SEEDS):
                values = list(deltas.values())
                mean = statistics.mean(values)
                half_width = T_CRITICAL * statistics.stdev(values) / math.sqrt(len(values))
                record.update({
                    "raw_mean_acc_pct": f"{100 * statistics.mean(r for r, p in pairs.values()):.6f}",
                    "preset_mean_acc_pct": f"{100 * statistics.mean(p for r, p in pairs.values()):.6f}",
                    "delta_acc_pp": f"{mean:.6f}",
                    "ci95_lower_pp": f"{mean - half_width:.6f}",
                    "ci95_upper_pp": f"{mean + half_width:.6f}",
                })
            records.append(record)

    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{dataset}_preset_none.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    incomplete = sum(r["status"] != "ok" for r in records)
    print(f"{dataset}: {len(models)} models x {len(presets)} presets = {len(records)} rows; "
          f"{incomplete} incomplete -> {dest}")
    if incomplete:
        print("  Incomplete rows are retained; see notes and n_pairs. Aggregate statistics are blank.")
    return incomplete


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=script_dir.parent,
                        help="Project root (default: parent of preset-none)")
    parser.add_argument("--output", type=Path, default=script_dir / "result",
                        help="Output directory (default: preset-none/result)")
    args = parser.parse_args()
    errors = 0
    for dataset, (folder, excluded) in DATASETS.items():
        try:
            errors += bool(process_dataset(args.root, args.output, dataset, folder, excluded))
        except (OSError, ValueError) as exc:
            print(f"ERROR {dataset}: {exc}")
            errors += 1
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
