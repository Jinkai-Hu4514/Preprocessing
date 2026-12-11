"""Decompose full-test accuracy variance and compare algorithms in the top stage.

Outputs are descriptive. Accuracy is on the 0–100 scale and differences are in
percentage points (pp). Algorithm means are compared with both the full
factorial mean and the all-none (Raw) mean for the same dataset and model.
Run with `python full_analyze/analyze.py`.
"""

import csv
from itertools import combinations, product
from math import fsum
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

ANALYSIS_DIR = Path(__file__).resolve().parent
RESULT_DIR = ANALYSIS_DIR / "results" / "analyze"
SEEDS = (42, 727, 914)
DATASETS = {
    "Elder": ("elder", 64, False, {"CSITime": "full_test", "ResNet2D": "full_test_resnet2d"}),
    "Gait": ("gait", 15, True, {"mlpmodel": "full_test", "WiFlexFormer": "full_test_wiflexformer"}),
    "Widar 3.0": ("widar3.0", 15, True, {"mlpmodel": "full_test", "ResNet1D": "full_test_resnet1d"}),
    "XRF55": ("xrf55", 15, False, {"ResNet1D": "full_test", "THAT": "full_test_that"}),
}
AMPLITUDE_STAGES = (
    ("Denoising", (
        ("wavelet", "Wavelet"),
        ("butterworth_o5_c0.3", "Butterworth"),
        ("savgol_w7_p3", "Savitzky-Golay"),
        ("bandpass_0.5-50", "Bandpass"),
        ("hampel_w5_s3", "Hampel"),
    )),
    ("Outlier handling", (("iqr", "IQR"), ("outlier_z-score", "Z-score"))),
    ("Normalization", (("z-score", "Z-score"), ("min-max", "Min-max"))),
)
PHASE_STAGE = (
    "Phase calibration",
    (("linear", "Linear"), ("polynomial_d3", "Polynomial"), ("stc", "STC"), ("robust", "Robust")),
)
MAIN_EFFECT_COLUMNS = {
    "Denoising": "denoising_main_effect_pct",
    "Outlier handling": "outlier_handling_main_effect_pct",
    "Phase calibration": "phase_calibration_main_effect_pct",
    "Normalization": "normalization_main_effect_pct",
    "Subcarrier interpolation": "subcarrier_interpolation_main_effect_pct",
}
PREPROCESSING_FIELDS = (
    "dataset", "model", "n_pipelines", "n_seeds", "mean_accuracy_pct", "total_ss_pp2",
    *MAIN_EFFECT_COLUMNS.values(), "all_interactions_pct", "top_preprocessing",
)
ALGORITHM_FIELDS = (
    "dataset", "model", "preprocessing", "algorithm", "algorithm_key", "n_pipelines", "n_seeds",
    "mean_accuracy_pct", "category_mean_accuracy_pct", "effect_vs_category_mean_pp",
    "raw_mean_accuracy_pct", "effect_vs_raw_pp",
)
SWITCH_FIELDS = (
    "dataset", "model", "preprocessing", "from_algorithm", "to_algorithm",
    "from_mean_accuracy_pct", "to_mean_accuracy_pct", "n_matched_runs",
    "mean_paired_difference_pp", *(f"seed_{seed}_difference_pp" for seed in SEEDS),
)


def full_test_stages(subcarriers, *, phase_calibration):
    stages = AMPLITUDE_STAGES
    if phase_calibration:
        stages = (*stages[:2], PHASE_STAGE, stages[2])
    interpolation = tuple(
        (f"{method}{subcarriers}", method.title())
        for method in ("linear", "cubic", "nearest", "decimate")
    )
    return (*stages, ("Subcarrier interpolation", interpolation))


def read_seed_scores(result_dir, dataset, model, seed, expected_pipelines):
    combined = result_dir / f"{dataset}_full_summary.csv"
    paths = [combined] if combined.is_file() else sorted(result_dir.glob(f"{dataset}_full_*_summary.csv"))
    if not paths:
        raise FileNotFoundError(f"No full-test summaries in {result_dir}")

    scores = {}
    split_digest = None
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["status"] != "ok" or row["model"].casefold() != model.casefold():
                    continue
                pipeline = tuple(row["combo_name"].split("+"))
                if int(row["seed"]) != seed or pipeline in scores:
                    raise ValueError(f"Unexpected seed or duplicate pipeline {pipeline} in {path}")
                accuracy = float(row["test_acc"])
                if not 0 <= accuracy <= 1:
                    raise ValueError(f"Invalid test accuracy for {pipeline} in {path}: {accuracy}")
                row_split = row["split_digest"]
                if not row_split or split_digest not in (None, row_split):
                    raise ValueError(f"Missing or inconsistent data split for {pipeline} in {path}")
                split_digest = row_split
                scores[pipeline] = 100 * accuracy

    if scores.keys() != expected_pipelines:
        missing = sorted(expected_pipelines - scores.keys())
        extra = sorted(scores.keys() - expected_pipelines)
        raise ValueError(f"Unexpected pipeline coverage in {result_dir} for {model}: {missing=}, {extra=}")
    return scores, split_digest


def read_raw_score(path, model, seed, split_digest):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["status"] == "ok" and row["model"].casefold() == model.casefold()
        ]

    if len(rows) != 1:
        raise ValueError(f"Expected one successful Raw result for {model} in {path}, got {len(rows)}")
    row = rows[0]
    if int(row["seed"]) != seed or row["split_digest"] != split_digest:
        raise ValueError(f"Raw and full-test splits differ for {model}, seed {seed}: {path}")
    accuracy = float(row["test_acc"])
    if not 0 <= accuracy <= 1:
        raise ValueError(f"Invalid Raw test accuracy for {model} in {path}: {accuracy}")
    return 100 * accuracy


def load_runs_by_seed(dataset, models, stages):
    data_dir = ANALYSIS_DIR.parent / f"test_{dataset}"
    method_keys = [[key for key, _ in methods] for _, methods in stages]
    expected_pipelines = set(product(*method_keys))
    runs = {model: {} for model in models}
    raw_scores = {model: [] for model in models}
    for seed in SEEDS:
        shared_split = None
        raw_path = data_dir / "raw_test" / f"result{seed}" / f"{dataset}_raw_summary.csv"
        for model, directory in models.items():
            result_dir = data_dir / directory / f"result{seed}"
            scores, split_digest = read_seed_scores(result_dir, dataset, model, seed, expected_pipelines)
            if shared_split not in (None, split_digest):
                raise ValueError(f"Models use different data splits for seed {seed}: {result_dir}")
            shared_split = split_digest
            runs[model][seed] = scores
            raw_scores[model].append(read_raw_score(raw_path, model, seed, split_digest))
    raw_means = {model: fmean(scores) for model, scores in raw_scores.items()}
    return runs, raw_means


def summarize_stage(pipeline_scores, stage_index, methods, overall_mean):
    by_method = {key: [] for key, _ in methods}
    for pipeline, score in pipeline_scores.items():
        by_method[pipeline[stage_index]].append(score)

    means = {key: fmean(scores) for key, scores in by_method.items()}
    sum_squares = fsum(
        len(scores) * (means[key] - overall_mean) ** 2 for key, scores in by_method.items()
    )
    return means, sum_squares


def compare_algorithms(seed_scores, stage_index, methods, means):
    pipelines = next(iter(seed_scores.values()))
    for (from_key, from_name), (to_key, to_name) in combinations(methods, 2):
        # Match on every other stage and subtract within each seed's data split.
        matches = [
            (pipeline, (*pipeline[:stage_index], to_key, *pipeline[stage_index + 1:]))
            for pipeline in pipelines if pipeline[stage_index] == from_key
        ]
        differences = {
            seed: fmean(scores[target] - scores[source] for source, target in matches)
            for seed, scores in seed_scores.items()
        }
        yield {
            "from_algorithm": from_name,
            "to_algorithm": to_name,
            "from_mean_accuracy_pct": means[from_key],
            "to_mean_accuracy_pct": means[to_key],
            "n_matched_runs": len(matches) * len(seed_scores),
            "mean_paired_difference_pp": fmean(differences.values()),
            **{f"seed_{seed}_difference_pp": delta for seed, delta in differences.items()},
        }


def analyze_model(dataset, model, seed_scores, stages, *, raw_mean):
    # The full factorial layout is validated for each seed by load_runs_by_seed.
    pipeline_scores = {
        pipeline: fmean(scores[pipeline] for scores in seed_scores.values())
        for pipeline in next(iter(seed_scores.values()))
    }
    overall_mean = fmean(pipeline_scores.values())
    total_ss = fsum((score - overall_mean) ** 2 for score in pipeline_scores.values())
    identity = {"dataset": dataset, "model": model}
    preprocessing_row = {
        **identity,
        "n_pipelines": len(pipeline_scores),
        "n_seeds": len(seed_scores),
        "mean_accuracy_pct": overall_mean,
        "total_ss_pp2": total_ss,
    }
    if min(pipeline_scores.values()) == max(pipeline_scores.values()):
        # Effect shares are undefined if every pipeline has the same accuracy.
        return preprocessing_row, [], []

    summaries = [
        summarize_stage(pipeline_scores, index, methods, overall_mean)
        for index, (_, methods) in enumerate(stages)
    ]
    main_ss = [sum_squares for _, sum_squares in summaries]
    top_index = max(range(len(stages)), key=main_ss.__getitem__)
    top_stage, top_methods = stages[top_index]
    top_means, _ = summaries[top_index]

    for (stage, _), sum_squares in zip(stages, main_ss):
        preprocessing_row[MAIN_EFFECT_COLUMNS[stage]] = 100 * sum_squares / total_ss
    # With balanced pipeline means, all variation beyond the main effects is interaction.
    interaction_ss = max(0.0, total_ss - fsum(main_ss))
    preprocessing_row["all_interactions_pct"] = 100 * interaction_ss / total_ss
    preprocessing_row["top_preprocessing"] = top_stage

    stage_identity = {**identity, "preprocessing": top_stage}
    category_mean = fmean(top_means.values())
    algorithm_rows = [
        {
            **stage_identity,
            "algorithm": label,
            "algorithm_key": key,
            "n_pipelines": len(pipeline_scores) // len(top_methods),
            "n_seeds": len(seed_scores),
            "mean_accuracy_pct": top_means[key],
            "category_mean_accuracy_pct": category_mean,
            "effect_vs_category_mean_pp": top_means[key] - category_mean,
            "raw_mean_accuracy_pct": raw_mean,
            "effect_vs_raw_pp": top_means[key] - raw_mean,
        }
        for key, label in top_methods
    ]
    switch_rows = [
        {**stage_identity, **comparison}
        for comparison in compare_algorithms(seed_scores, top_index, top_methods, top_means)
    ]
    return preprocessing_row, algorithm_rows, switch_rows


def write_reports(reports, *, result_dir=RESULT_DIR):
    result_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=result_dir) as staging_dir:
        # Finish writing each file before replacing any existing report.
        for filename, fields, rows in reports:
            with (Path(staging_dir) / filename).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({
                        key: round(value, 8) if isinstance(value, float) else value
                        for key, value in row.items()
                    })
        for filename, _, rows in reports:
            output = result_dir / filename
            (Path(staging_dir) / filename).replace(output)
            print(f"{output} ({len(rows)} rows)")


def main():
    preprocessing_rows = []
    algorithm_rows = []
    switch_rows = []
    for dataset, (data_folder, subcarriers, phase_calibration, models) in DATASETS.items():
        stages = full_test_stages(subcarriers, phase_calibration=phase_calibration)
        runs_by_model, raw_means = load_runs_by_seed(data_folder, models, stages)
        for model, seed_scores in runs_by_model.items():
            model_label = "MLP" if model == "mlpmodel" else model
            preprocessing, algorithms, switches = analyze_model(
                dataset, model_label, seed_scores, stages, raw_mean=raw_means[model]
            )
            preprocessing_rows.append(preprocessing)
            algorithm_rows.extend(algorithms)
            switch_rows.extend(switches)

    write_reports((
        ("01_preprocessing_effects.csv", PREPROCESSING_FIELDS, preprocessing_rows),
        ("02_algorithm_effects.csv", ALGORITHM_FIELDS, algorithm_rows),
        ("03_algorithm_switches.csv", SWITCH_FIELDS, switch_rows),
    ))


if __name__ == "__main__":
    main()
