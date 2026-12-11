import json
from pathlib import Path
import math
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gpusched.contracts.version import CONTRACT_VERSION
from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.workload_file import load_workload
from gpusched.contracts import formulas
from gpusched.contracts.enums import EventType
from gpusched.contracts.event_log import read_event_log
from gpusched.eval.metrics import (
    p_eval_series,
    reconstruct_gpu_free,
    time_average,
)
from gpusched.contracts.workload_file import load_workload


def load_inputs(config_path, manifest_path, results_path):
    cfg = ExperimentConfig.load(config_path)

    with Path(manifest_path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)

    with Path(results_path).open(encoding="utf-8") as stream:
        marl_results = json.load(stream)

    if not isinstance(manifest.get("test_profiles"), list):
        raise ValueError("Manifest thiếu danh sách test_profiles.")

    if not isinstance(marl_results.get("runs"), list):
        raise ValueError("test_results.json thiếu danh sách runs.")

    return cfg, manifest, marl_results



def match_workloads(manifest, marl_results, project_root):
    project_root = Path(project_root).resolve()
    workload_index = {}

    for profile in manifest["test_profiles"]:
        workload_path = Path(profile["workload"])
        if not workload_path.is_absolute():
            workload_path = project_root / workload_path

        if not workload_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy workload: {workload_path}")

        header, _jobs = load_workload(workload_path)
        offered_load = round(float(profile["offered_load"]), 8)
        key = (header.workload_id, offered_load)

        if key in workload_index:
            raise ValueError(f"Workload bị lặp trong manifest: {key}")

        workload_index[key] = (workload_path, header.content_hash)

    matches = []
    for run in marl_results["runs"]:
        key = (run["workload_id"], round(float(run["offered_load"]), 8))

        if key not in workload_index:
            raise ValueError(f"Không tìm thấy workload cho run: {key}")

        workload_path, expected_hash = workload_index[key]
        if run["workload_hash"] != expected_hash:
            raise ValueError(f"Workload hash không khớp cho run: {key}")

        matches.append((run, workload_path))

    return matches


def evaluate_marl_log(workload_path, log_path, cfg):
    _header, jobs = load_workload(workload_path)
    records = list(read_event_log(log_path))

    if not jobs or not records:
        raise ValueError(f"Workload hoặc event log rỗng: {log_path}")

    terminal_time = max(record.time for record in records)
    if terminal_time <= 0:
        raise ValueError(f"terminal_time không hợp lệ: {log_path}")

    p_series = p_eval_series(jobs, cfg.frag)
    free_series = reconstruct_gpu_free(records, cfg.env)

    times = {0.0, terminal_time}
    times.update(t for t, _ in p_series if 0.0 <= t <= terminal_time)
    times.update(t for t, _ in free_series if 0.0 <= t <= terminal_time)
    times = sorted(times)

    p_index = 0
    free_index = 0
    series = {
        "f_eval": [],
        "b4": [],
        "gpu_utilization_global": [],
    }

    for now in times:
        while p_index + 1 < len(p_series) and p_series[p_index + 1][0] <= now:
            p_index += 1
        while free_index + 1 < len(free_series) and free_series[free_index + 1][0] <= now:
            free_index += 1

        p = p_series[p_index][1]
        free = free_series[free_index][1]
        flat_free = [gpus for cluster in free for gpus in cluster]

        f_eval = sum(
            formulas.fragmentation(gpus, p, cfg.workload.gpu_demands)
            for gpus in flat_free
        )
        gpu_utilization = 1.0 - sum(flat_free) / cfg.env.total_gpus
        b4 = formulas.b4(
            flat_free,
            cfg.env.gpu_per_node,
            cfg.evaluation.epsilon_b,
        )

        series["f_eval"].append((now, f_eval))
        series["b4"].append((now, b4))
        series["gpu_utilization_global"].append((now, gpu_utilization))

    metrics = {
        name: time_average(values, 0.0, terminal_time)
        for name, values in series.items()
    }

    jobs_by_id = {job.job_id: job for job in jobs}
    allocated_at = {}

    for record in records:
        if record.event_type == EventType.ALLOCATE and record.job_id is not None:
            if record.job_id not in jobs_by_id:
                raise ValueError(f"Log có job_id không thuộc workload: {record.job_id}")
            allocated_at.setdefault(record.job_id, record.time)

    waits = [
        max(0.0, allocated_at[job.job_id] - job.arrival_time)
        for job in jobs
        if job.job_id in allocated_at
    ]

    metrics["allocation_success_rate"] = len(allocated_at) / len(jobs)
    metrics["waiting_mean"] = sum(waits) / len(waits) if waits else None
    metrics["waiting_p95"] = (
        formulas.percentile_nearest_rank(waits, 0.95) if waits else None
    )

    return metrics


def evaluate_matched_runs(matches, cfg, config_hash):
    rows = []

    for run, workload_path in matches:
        metrics = evaluate_marl_log(workload_path, run["event_log"], cfg)

        expected_f_eval = run["metrics"]["f_eval"]
        actual_f_eval = metrics["f_eval"]

        if not math.isclose(
            actual_f_eval,
            expected_f_eval,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                f"F_eval không khớp cho {run['event_log']}: "
                f"log={actual_f_eval}, test_results={expected_f_eval}"
            )

        header, _jobs = load_workload(workload_path)

        rows.append({
            "workload_id": header.workload_id,
            "workload_hash": header.content_hash,
            "workload_seed": header.seed,
            "offered_load": run["offered_load"],
            "baseline": "marl_argmax",
            "policy_seed": run["seed"],
            "config_hash": config_hash,
            "contract_version": CONTRACT_VERSION,
            **metrics,
        })

    return rows

def comparison_key(row):
    return (
        str(row["workload_id"]),
        str(row["workload_hash"]),
        round(float(row["offered_load"]), 8),
    )


def write_combined_csv(baseline_csv, output_csv, marl_rows):
    with Path(baseline_csv).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        baseline_rows = list(reader)

    if not fieldnames:
        raise ValueError(f"CSV baseline thiếu header: {baseline_csv}")

    baseline_keys = {comparison_key(row) for row in baseline_rows}

    seen_marl = set()
    for row in marl_rows:
        key = comparison_key(row)
        if key not in baseline_keys:
            raise ValueError(f"Không có baseline cùng workload/hash/load: {key}")

        run_key = (*key, int(row["policy_seed"]))
        if run_key in seen_marl:
            raise ValueError(f"Run MARL bị lặp: {run_key}")
        seen_marl.add(run_key)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(baseline_rows)
        writer.writerows(marl_rows)

    print(f"Đã ghi {len(baseline_rows) + len(marl_rows)} dòng vào {output_csv}")

def main():
    config_path = PROJECT_ROOT / "configs/v1_calibrated_philly_pooled.json"
    manifest_path = (
        PROJECT_ROOT / "results/t6_2_philly_pooled/manifest_snapshot.json"
    )
    results_path = PROJECT_ROOT / "results/t6_2_philly_pooled/test_results.json"
    baseline_csv = (
        PROJECT_ROOT / "results/t6_3_baselines_philly_pooled_full/metrics.csv"
    )
    output_csv = (
        PROJECT_ROOT / "results/t6_3_comparison_philly_pooled/combined_metrics.csv"
    )

    cfg, manifest, marl_results = load_inputs(
        config_path,
        manifest_path,
        results_path,
    )

    matches = match_workloads(manifest, marl_results, PROJECT_ROOT)
    marl_rows = evaluate_matched_runs(
        matches,
        cfg,
        marl_results["config_hash"],
    )

    write_combined_csv(baseline_csv, output_csv, marl_rows)


if __name__ == "__main__":
    main()