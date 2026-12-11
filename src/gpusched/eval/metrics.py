"""Cum 4 - T4.3 | Metric danh gia tu C1 + C3 | Cam nang: phieu B4 | Spec: EV03-EV10 | Test: TST17, QD3
BAT BUOC dung contracts/formulas.py cho F, B4, L, percentile.

TODO(C4):
  [ ] p_eval_series(jobs, frag): EMA (alpha_ema, p_init) cap nhat CHI theo ARRIVAL ngoai trong C1 => giong het giua
      moi scheduler; khong doc queue/p_tilde cua scheduler; khong dua nguoc vao policy/reward (TST17).
  [ ] reconstruct(records, env): gpu_free tung node theo thoi gian tu ALLOCATE/COMPLETE (gpu_free_after).
  [ ] time_average(series, t_start, t_end): tich phan theo KHOANG giua timestamp (khong trung binh theo so event).
  [ ] F_eval, B4, utilization (toan cum + tung cluster), L; waiting mean/p95 (percentile_nearest_rank), rieng job 4 GPU;
      makespan, completed, unschedulable, defer, forward forced/proactive, ty le initial == final.
  [ ] aggregate_blocking(records): chi so chinh = pooled sum(n_blocked)/sum(n_g) tren ban ghi n_g > 0; mau n_g = 0 la N/A.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..contracts.config import EnvironmentConfig, FragmentationConfig
from ..contracts.event_log import EventRecord
from ..contracts.workload_file import JobRecord
from ..contracts.formulas import ema_update
from ..contracts.enums import EventType


def p_eval_series(jobs: Sequence[JobRecord], frag: FragmentationConfig) -> List[Tuple[float, Tuple[float, ...]]]:
    p = tuple(frag.p_init)
    series = [(0.0, p)]

    for job in sorted(jobs, key=lambda item: item.arrival_time):
        p = ema_update(p, job.gpu_req, frag.gpu_demands, frag.alpha_ema)
        series.append((job.arrival_time, p))

    return series


def reconstruct_gpu_free(records: Sequence[EventRecord], env: EnvironmentConfig) -> List[Tuple[float, List[List[int]]]]:
    gpu_free = [
        [env.gpu_per_node for _ in range(env.nodes_per_cluster)]
        for _ in range(env.num_clusters)
    ]
    series = [(0.0, [row.copy() for row in gpu_free])]

    for record in records:
        if record.event_type not in (EventType.ALLOCATE, EventType.COMPLETE):
            continue

        if record.cluster is None or record.node is None:
            raise ValueError("ALLOCATE/COMPLETE lacks of cluster or node")
        if record.gpu_free_after is None:
            raise ValueError("ALLOCATE/COMPLETE lacks gpu_free_after")
        if not (0 <= record.cluster < env.num_clusters):
            raise ValueError("cluster in event log out of limit")
        if not (0 <= record.node < env.nodes_per_cluster):
            raise ValueError("node in event log out of limit")
        if not (0 <= record.gpu_free_after <= env.gpu_per_node):
            raise ValueError("gpu_free_after ngoài giới hạn")

        gpu_free[record.cluster][record.node] = record.gpu_free_after
        snapshot = [row.copy() for row in gpu_free]
        series.append((record.time, snapshot))

    return series


def time_average(series: Sequence[Tuple[float, float]], t_start: float,t_end: float) -> float:
    if t_end <= t_start:
        raise ValueError(" t_end > t_start")
    if not series:
        raise ValueError("series empty")

    ordered = sorted(series, key=lambda point: point[0])

    current_value = None
    for timestamp, value in ordered:
        if timestamp > t_start:
            break
        current_value = value

    if current_value is None:
        raise ValueError("Chuỗi không có giá trị tại hoặc trước t_start")

    cursor = t_start
    area = 0.0

    for timestamp, value in ordered:
        if timestamp <= t_start:
            continue
        if timestamp >= t_end:
            break

        area += current_value * (timestamp - cursor)
        cursor = timestamp
        current_value = value

    area += current_value * (t_end - cursor)
    return area / (t_end - t_start)


def aggregate_blocking(records: Sequence[EventRecord]) -> Dict[str, Optional[float]]:
    total_n_g = 0
    total_n_blocked = 0

    for record in records:
        if record.event_type not in (EventType.DEFER, EventType.SELECT_CLUSTER):
            continue

        if record.n_g is None or record.n_blocked is None:
            raise ValueError("DEFER/SELECT CLUSTER lacks of n_g or n_blocked")
        if record.n_g < 0 or not 0 <= record.n_blocked <= record.n_g:
            raise ValueError("n_g or n_blocked Invalid")
        if record.n_g == 0:
            continue
        total_n_blocked += record.n_blocked
        total_n_g += record.n_g

    return {
        "total_n_g": float(total_n_g),
        "total_n_blocked": float(total_n_blocked),
        "cpu_ram_blocked_ratio": (
            total_n_blocked / total_n_g if total_n_g > 0 else None
        ),
    }
