"""Compare all algorithm means with the full factorial mean and all-none (Raw).

Run with `python full_analyze/analyze_pipline_none.py`. Each algorithm is
averaged across all settings of the other stages and all three seeds.
Accuracy is expressed as a percentage, and both differences are in pp.
"""

from statistics import fmean

from analyze import (
    ANALYSIS_DIR,
    DATASETS,
    full_test_stages,
    load_runs_by_seed,
    write_reports,
)

OUTPUT_DIR = ANALYSIS_DIR / "results" / "pipline_none"
FIELDS = (
    "dataset", "model", "preprocessing", "algorithm", "algorithm_key",
    "n_pipelines", "n_seeds", "n_runs", "mean_accuracy_pct",
    "category_mean_accuracy_pct", "effect_vs_category_mean_pp",
    "raw_mean_accuracy_pct", "effect_vs_raw_pp",
)


def summarize_algorithms(dataset, model, stages, scores_by_seed, raw_mean):
    n_seeds = len(scores_by_seed)
    for stage_index, (stage, methods) in enumerate(stages):
        scores_by_method = {key: [] for key, _ in methods}
        for scores in scores_by_seed.values():
            for pipeline, accuracy in scores.items():
                scores_by_method[pipeline[stage_index]].append(accuracy)

        means = {key: fmean(scores) for key, scores in scores_by_method.items()}
        category_mean = fmean(means.values())
        for key, label in methods:
            marginal_mean = means[key]
            n_runs = len(scores_by_method[key])
            yield {
                "dataset": dataset,
                "model": model,
                "preprocessing": stage,
                "algorithm": label,
                "algorithm_key": key,
                "n_pipelines": n_runs // n_seeds,
                "n_seeds": n_seeds,
                "n_runs": n_runs,
                "mean_accuracy_pct": marginal_mean,
                "category_mean_accuracy_pct": category_mean,
                "effect_vs_category_mean_pp": marginal_mean - category_mean,
                "raw_mean_accuracy_pct": raw_mean,
                "effect_vs_raw_pp": marginal_mean - raw_mean,
            }


def iter_dataset_summaries():
    for dataset, (data_folder, subcarriers, phase_calibration, models) in DATASETS.items():
        stages = full_test_stages(subcarriers, phase_calibration=phase_calibration)
        runs_by_model, raw_means = load_runs_by_seed(data_folder, models, stages)
        rows = []

        for model, scores_by_seed in runs_by_model.items():
            model_label = "MLP" if model == "mlpmodel" else model
            rows.extend(summarize_algorithms(dataset, model_label, stages, scores_by_seed, raw_means[model]))

        yield data_folder, rows


def main():
    reports = []
    for data_folder, rows in iter_dataset_summaries():
        filename_prefix = "widar" if data_folder == "widar3.0" else data_folder
        reports.append((f"{filename_prefix}_analyze_pipline_none.csv", FIELDS, rows))

    write_reports(reports, result_dir=OUTPUT_DIR)


if __name__ == "__main__":
    main()
