"""Cum 4 - T4.3 | Evaluator: doc C1 + C3 -> bang metric | Cam nang: phieu B4 | Spec: EV01-EV12 | Test: IC1

TODO(C4):
  [ ] evaluate_run(workload_path, log_path, cfg): kiem hash C1, goi metrics.py, tra dict metric (finite hoac None = N/A).
  [ ] So sanh nhieu scheduler: cung C1 hash, moi scheduler mot log rieng; ghi CSV results/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence
import json
import math
import csv

from ..contracts import formulas
from ..contracts.enums import EventType
from ..contracts.event_log import read_event_log
from ..contracts.version import CONTRACT_VERSION
from ..contracts.workload_file import load_workload
from .metrics import (
    aggregate_blocking,
    p_eval_series,
    reconstruct_gpu_free,
    time_average,
)
from ..contracts.config import ExperimentConfig


def evaluate_run(workload_path: str | Path, log_path: str | Path, cfg: ExperimentConfig) -> Dict[str, Optional[float]]:
    header, jobs = load_workload(workload_path)
    if not jobs:
        raise ValueError("Workload empty")

    log_path = Path(log_path)
    metadata_path = log_path.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    expected = {
        "workload_hash": header.content_hash,
        "config_hash": cfg.config_hash(),
        "contract_version": CONTRACT_VERSION,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Metadata không khớp ở trường {key}.")

    terminal_time = metadata.get("terminal_time")
    if (
        isinstance(terminal_time, bool)
        or not isinstance(terminal_time, (int, float))
        or not math.isfinite(terminal_time)
        or terminal_time <= 0
    ):
        raise ValueError("terminal_time trong metadata không hợp lệ.")

    records = list(read_event_log(log_path))
    p_series = p_eval_series(jobs, cfg.frag)
    free_series = reconstruct_gpu_free(records, cfg.env)

    # Hợp nhất các thời điểm arrival và thay đổi tài nguyên.
    times = {0.0, float(terminal_time)}
    times.update(t for t, _ in p_series if 0.0 <= t <= terminal_time)
    times.update(t for t, _ in free_series if 0.0 <= t <= terminal_time)
    times = sorted(times)

    p_index = free_index = 0
    metric_series = {
        "f_eval": [],
        "b4": [],
        "gpu_utilization_global": [],
        "load_imbalance": [],
    }
    for cluster in range(cfg.env.num_clusters):
        metric_series[f"gpu_utilization_cluster_{cluster}"] = []

    for now in times:
        while p_index + 1 < len(p_series) and p_series[p_index + 1][0] <= now:
            p_index += 1
        while free_index + 1 < len(free_series) and free_series[free_index + 1][0] <= now:
            free_index += 1

        p = p_series[p_index][1]
        free = free_series[free_index][1]
        flat_free = [g for cluster in free for g in cluster]

        cluster_util = [
            1.0 - sum(cluster_free) /
            (cfg.env.nodes_per_cluster * cfg.env.gpu_per_node)
            for cluster_free in free
        ]
        global_util = 1.0 - sum(flat_free) / cfg.env.total_gpus
        f_eval = sum(
            formulas.fragmentation(g, p, cfg.workload.gpu_demands)
            for g in flat_free
        )

        values = {
            "f_eval": f_eval,
            "b4": formulas.b4(
                flat_free, cfg.env.gpu_per_node, cfg.evaluation.epsilon_b
            ),
            "gpu_utilization_global": global_util,
            "load_imbalance": formulas.load_imbalance(cluster_util),
        }
        for name, value in values.items():
            metric_series[name].append((now, value))
        for cluster, value in enumerate(cluster_util):
            metric_series[f"gpu_utilization_cluster_{cluster}"].append((now, value))

    metrics = {
        name: time_average(series, 0.0, float(terminal_time))
        for name, series in metric_series.items()
    }

    jobs_by_id = {job.job_id: job for job in jobs}
    allocations = [
        r for r in records
        if r.event_type == EventType.ALLOCATE and r.job_id is not None
    ]
    allocated_at = {}
    for record in allocations:
        if record.job_id not in jobs_by_id:
            raise ValueError(f"Log có job_id lạ: {record.job_id}")
        allocated_at.setdefault(record.job_id, record.time)

    waits = [
        max(0.0, allocated_at[job.job_id] - job.arrival_time)
        for job in jobs
        if job.job_id in allocated_at
    ]
    waits_gpu4 = [
        max(0.0, allocated_at[job.job_id] - job.arrival_time)
        for job in jobs
        if job.gpu_req == 4 and job.job_id in allocated_at
    ]

    completed = {
        r.job_id for r in records
        if r.event_type == EventType.COMPLETE and r.job_id is not None
    }
    unschedulable = {
        r.job_id for r in records
        if r.event_type == EventType.UNSCHEDULABLE and r.job_id is not None
    }
    forwards = [r for r in records if r.event_type == EventType.FORWARD]
    attempts = sum(r.event_type == EventType.SELECT_CLUSTER for r in records)
    comparable_allocations = [
        r for r in allocations
        if r.initial_cluster is not None and r.cluster is not None
    ]

    metrics.update({
        "waiting_mean": sum(waits) / len(waits) if waits else None,
        "waiting_p95": (
            formulas.percentile_nearest_rank(waits, 0.95) if waits else None
        ),
        "waiting_gpu4_mean": (
            sum(waits_gpu4) / len(waits_gpu4) if waits_gpu4 else None
        ),
        "waiting_gpu4_p95": (
            formulas.percentile_nearest_rank(waits_gpu4, 0.95)
            if waits_gpu4 else None
        ),
        "makespan": float(terminal_time),
        "completed": float(len(completed)),
        "unschedulable": float(len(unschedulable)),
        "defer_count": float(sum(r.event_type == EventType.DEFER for r in records)),
        "forward_total": float(len(forwards)),
        "forward_forced": float(sum(r.is_forced is True for r in forwards)),
        "forward_proactive": float(sum(r.is_forced is False for r in forwards)),
        "forward_per_attempt": len(forwards) / attempts if attempts else None,
        "initial_equals_final_rate": (
            sum(r.initial_cluster == r.cluster for r in comparable_allocations)
            / len(comparable_allocations)
            if comparable_allocations else None
        ),
        "allocation_success_rate": len(allocated_at) / len(jobs),
    })
    metrics.update(aggregate_blocking(records))

    if any(
        value is not None and not math.isfinite(float(value))
        for value in metrics.values()
    ):
        raise ValueError("Evaluator tạo ra metric không hữu hạn.")

    return metrics


def evaluate( workload_paths: Sequence[str | Path], log_root: str | Path, 
             cfg: ExperimentConfig, out_csv: str | Path) -> list[dict]:
    rows = []
    log_root = Path(log_root)

    for workload_path in workload_paths:
        header, _ = load_workload(workload_path)
        workload_log_dir = log_root / header.workload_id
        log_paths = sorted(workload_log_dir.glob("*/seed_*.jsonl"))

        if not log_paths:
            raise FileNotFoundError(
                f"Không tìm thấy event log cho workload {header.workload_id}"
            )

        for log_path in log_paths:
            metadata_path = log_path.with_suffix(".meta.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

            metrics = evaluate_run(workload_path, log_path, cfg)

            rows.append({
                "workload_id": header.workload_id,
                "workload_hash": header.content_hash,
                "workload_seed": header.seed,
                "offered_load": header.generator_params.get(
                    "target_offered_load",
                    header.generator_params.get("offered_load"),
                ),
                "baseline": metadata["baseline"],
                "policy_seed": metadata["seed"],
                "config_hash": metadata["config_hash"],
                "contract_version": metadata["contract_version"],
                **metrics,
            })

    if not rows:
        raise ValueError("Không có run nào để ghi kết quả.")

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows