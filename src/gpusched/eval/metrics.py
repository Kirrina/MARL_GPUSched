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


def p_eval_series(jobs: Sequence[JobRecord], frag: FragmentationConfig) -> List[Tuple[float, Tuple[float, ...]]]:
    raise NotImplementedError("TODO(C4) T4.3")


def reconstruct_gpu_free(records: Sequence[EventRecord], env: EnvironmentConfig) -> List[Tuple[float, List[List[int]]]]:
    raise NotImplementedError("TODO(C4) T4.3")


def time_average(series: Sequence[Tuple[float, float]], t_end: float) -> float:
    raise NotImplementedError("TODO(C4) T4.3")


def aggregate_blocking(records: Sequence[EventRecord]) -> Dict[str, Optional[float]]:
    raise NotImplementedError("TODO(C4) T4.3")
