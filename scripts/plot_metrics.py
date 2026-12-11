import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


METRICS = (
    ("f_eval", "F_eval — thấp hơn tốt hơn", "min"),
    ("b4", "B4 — thấp hơn tốt hơn", "min"),
    ("load_imbalance", "Load imbalance giữa cluster (L) — thấp hơn tốt hơn", "min"),
    ("waiting_mean", "Waiting mean (s) — thấp hơn tốt hơn", "min"),
    ("waiting_p95", "Waiting p95 (s) — thấp hơn tốt hơn", "min"),
    ("allocation_success_rate", "Tỷ lệ allocate — cao hơn tốt hơn", "max"),
    ("gpu_utilization_global", "GPU utilization — chỉ số chẩn đoán", "context"),
)

COLORS = {
    "random_valid": "#0072B2",
    "first_fit": "#E69F00",
    "best_fit": "#009E73",
    "rr_best_fit": "#D55E00",
    "marl_argmax": "#CC79A7",
}


def read_groups(csv_path):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            offered_load = row.get("offered_load") or ""
            key = (
                row["workload_id"],
                row["workload_hash"],
                offered_load,
            )
            method = row["baseline"]

            for metric, _, _ in METRICS:
                raw_value = row.get(metric, "")
                if raw_value == "":
                    continue

                value = float(raw_value)
                if math.isfinite(value):
                    groups[key][method][metric].append(value)

    if not groups:
        raise ValueError("CSV không có metric để vẽ.")

    return groups


def draw_group(group_key, methods, output_path):
    workload_id, workload_hash, offered_load = group_key
    fig, axes = plt.subplots(4, 2, figsize=(13, 11))
    axes = axes.flatten()

    for ax, (metric, title, direction) in zip(axes, METRICS):
        entries = [
            (method, values[metric])
            for method, values in methods.items()
            if values.get(metric)
        ]
        if not entries:
            ax.set_title(title)
            ax.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center")
            ax.axis("off")
            continue

        means = {
            method: statistics.mean(values)
            for method, values in entries
        }
        if direction == "min":
            best_value = min(means.values())
            entries.sort(key=lambda item: means[item[0]])
        elif direction == "max":
            best_value = max(means.values())
            entries.sort(key=lambda item: means[item[0]], reverse=True)
        else:
            best_value = None
            entries.sort(key=lambda item: item[0])

        max_extent = max(
            means[method] + (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
            for method, values in entries
        )
        x_limit = max_extent * 1.4 if max_extent > 0 else 1.0

        for y, (method, values) in enumerate(entries):
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else None
            color = COLORS.get(method, "#777777")

            ax.barh(y, mean, color=color, height=0.62)

            if sd is not None:
                ax.errorbar(
                    mean, y, xerr=sd, fmt="none",
                    ecolor="#222222", capsize=3, linewidth=1.2,
                )

            if best_value is not None and math.isclose(
                mean, best_value, rel_tol=1e-9, abs_tol=1e-12
            ):
                label = f"{method} [BEST]"
            else:
                label = method

            value_label = f"{mean:.3g}"
            if sd is not None:
                value_label += f" ± {sd:.2g} (n={len(values)})"
            else:
                value_label += " (n=1)"

            extent = mean + (sd or 0.0)
            ax.text(
                extent + x_limit * 0.025, y, value_label,
                va="center", ha="left", fontsize=9,
            )

        ax.set_yticks(range(len(entries)))
        ax.set_yticklabels([
            (
                f"{method} [BEST]"
                if best_value is not None and math.isclose(
                    means[method], best_value, rel_tol=1e-9, abs_tol=1e-12
                )
                else method
            )
            for method, _ in entries
        ])
        ax.invert_yaxis()
        ax.set_xlim(left=0, right=x_limit)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[len(METRICS):]:
        ax.axis("off")
    load_label = f"offered load {offered_load}" if offered_load else "load n/a"
    fig.suptitle(
        f"{workload_id} · {load_label}\nworkload hash {workload_hash[:12]}…",
        fontsize=14, fontweight="bold",
    )
    fig.text(
        0.5, 0.935,
        "[BEST] là tốt nhất trong các run đang vẽ · "
        "thanh sai số là độ lệch chuẩn giữa seed",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    groups = read_groups(args.csv)
    output_dir = Path(args.out_dir)

    for group_key, methods in groups.items():
        workload_id, _workload_hash, offered_load = group_key
        suffix = offered_load.replace(".", "") if offered_load else "na"
        filename = re.sub(
            r"[^A-Za-z0-9_-]+", "_",
            f"{workload_id}_load_{suffix}.png",
        )
        draw_group(group_key, methods, output_dir / filename)
        print(f"Saved: {output_dir / filename}")


if __name__ == "__main__":
    main()