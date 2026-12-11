import csv
import json
import statistics
from pathlib import Path


def compare_marl_seeds(result_paths, baseline_csv, baseline_name="best_fit"):
    metrics = (
        "f_eval",
        "b4",
        "load_imbalance",
        "waiting_mean",
        "waiting_p95",
        "allocation_success_rate",
        "unschedulable",
        "completed",
    )

    def mean_sd(values):
        values = [float(value) for value in values if value is not None]
        mean = statistics.mean(values) if values else None
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return mean, sd

    marl_by_hash = {}
    config_hashes = set()

    for path in result_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        config_hashes.add(data["config_hash"])

        for run in data["runs"]:
            marl_by_hash.setdefault(run["workload_hash"], []).append(run)

    if len(config_hashes) != 1:
        raise ValueError(f"MARL config hash không đồng nhất: {config_hashes}")

    marl_config_hash = next(iter(config_hashes))

    with Path(baseline_csv).open(newline="", encoding="utf-8") as stream:
        baseline_rows = [
            row for row in csv.DictReader(stream)
            if row["baseline"] == baseline_name
        ]

    results = []

    for workload_hash, marl_runs in sorted(marl_by_hash.items()):
        matching_bf = [
            row for row in baseline_rows
            if row["workload_hash"] == workload_hash
            and row["config_hash"] == marl_config_hash
        ]

        if not matching_bf:
            raise ValueError(
                f"Không có {baseline_name} cùng workload/config: "
                f"{marl_runs[0]['workload_id']}"
            )

        row = {
            "profile": marl_runs[0]["profile"],
            "offered_load": marl_runs[0]["offered_load"],
            "workload_id": marl_runs[0]["workload_id"],
            "workload_hash": workload_hash,
            "marl_seed_count": len({run["seed"] for run in marl_runs}),
            "best_fit_seed_count": len(matching_bf),
        }

        for metric in metrics:
            marl_mean, marl_sd = mean_sd(
                run["metrics"].get(metric) for run in marl_runs
            )
            bf_mean, bf_sd = mean_sd(
                baseline.get(metric) for baseline in matching_bf
            )
            row[f"{metric}_marl_mean"] = marl_mean
            row[f"{metric}_marl_sd"] = marl_sd
            row[f"{metric}_best_fit_mean"] = bf_mean
            row[f"{metric}_best_fit_sd"] = bf_sd

        bf_f = row["f_eval_best_fit_mean"]
        row["f_ratio_marl_to_best_fit"] = (
            row["f_eval_marl_mean"] / bf_f if bf_f else None
        )
        results.append(row)

    return sorted(results, key=lambda row: (row["profile"], row["offered_load"]))

def write_plot_csv(result_paths, baseline_csv, output_csv):
    with Path(baseline_csv).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        baseline_rows = list(reader)

    if not fieldnames:
        raise ValueError("Baseline CSV thiếu header")

    def key(row):
        return (
            row["workload_id"],
            row["workload_hash"],
            round(float(row["offered_load"]), 8),
        )

    baseline_by_key = {}
    for row in baseline_rows:
        baseline_by_key.setdefault(key(row), row)

    marl_rows = []
    seeds_by_workload = {}

    for result_path in result_paths:
        data = json.loads(Path(result_path).read_text(encoding="utf-8"))

        for run in data["runs"]:
            k = key(run)
            reference = baseline_by_key.get(k)
            if reference is None:
                raise ValueError(f"Không có baseline cùng workload/hash: {k}")
            if reference["config_hash"] != data["config_hash"]:
                raise ValueError(f"Config hash không khớp: {run['workload_id']}")

            seed = int(run["seed"])
            seeds_by_workload.setdefault(k, set()).add(seed)

            row = dict(reference)
            row["baseline"] = "marl_argmax"
            row["policy_seed"] = str(seed)
            row["config_hash"] = data["config_hash"]

            for name, value in run["metrics"].items():
                if name in fieldnames:
                    row[name] = "" if value is None else str(value)

            marl_rows.append(row)

    if any(len(seeds) != 3 for seeds in seeds_by_workload.values()):
        raise ValueError("Mỗi workload phải có đúng 3 seed MARL.")

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(baseline_rows)
        writer.writerows(marl_rows)

    print(f"Đã ghi CSV: {output_csv}")

if __name__ == "__main__":
    rows = compare_marl_seeds(
        [
            "results/t6_2_profile_mix_selected_seed0/test_results.json",
            "results/t6_2_profile_mix_selected_seed1/test_results.json",
            "results/t6_2_profile_mix_selected_seed2/test_results.json",
        ],
        "results/t6_3_baselines_philly_pooled_full/metrics.csv",
    )

    write_plot_csv(
        [
            "results/t6_2_profile_mix_selected_seed0/test_results.json",
            "results/t6_2_profile_mix_selected_seed1/test_results.json",
            "results/t6_2_profile_mix_selected_seed2/test_results.json",
        ],
        "results/t6_3_baselines_philly_pooled_full/metrics.csv",
        "results/t6_2_profile_mix_selected_3seed/combined_metrics.csv",
    )

    for row in rows:
        print(
            f'{row["workload_id"]} | '
            f'F: MARL {row["f_eval_marl_mean"]:.4f} ± {row["f_eval_marl_sd"]:.4f}, '
            f'BF {row["f_eval_best_fit_mean"]:.4f} | '
            f'L: MARL {row["load_imbalance_marl_mean"]:.6f} ± '
            f'{row["load_imbalance_marl_sd"]:.6f}, '
            f'BF {row["load_imbalance_best_fit_mean"]:.6f} | '
            f'B4: MARL {row["b4_marl_mean"]:.4f}, '
            f'BF {row["b4_best_fit_mean"]:.4f} | '
            f'wait mean: MARL {row["waiting_mean_marl_mean"]:.2f}, '
            f'BF {row["waiting_mean_best_fit_mean"]:.2f} | '
            f'wait p95: MARL {row["waiting_p95_marl_mean"]:.2f}, '
            f'BF {row["waiting_p95_best_fit_mean"]:.2f} | '
            f'F ratio {row["f_ratio_marl_to_best_fit"]:.3f}'
        )