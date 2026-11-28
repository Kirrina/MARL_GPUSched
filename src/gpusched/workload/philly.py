"""Cum 6 - T6.1 | Microsoft Philly -> C1 | Cam nang: phieu B1.2 | Spec: W02, W03, W05, D4 | Test: TST18 (Philly)

TODO(C6):
  [ ] inspect_trace_schema(raw_path): liet ke cot/truong THAT, so ban ghi, thieu timestamp, phan bo GPU. Khong doan ten cot.
  [ ] preprocess_philly: CHI GIU successful, mot attempt, single-node, GPU demand DUNG {1,2,4}, end > start.
      Job > 4 GPU, GPU = 3, GPU phan so => LOAI, KHONG clamp. Ghi filter_stats theo tung ly do.
  [ ] arrival = (submit - min_submit) / trace_time_scale (chi scale arrival); duration = end - start GIU NGUYEN.
  [ ] CPU/RAM sinh theo cpu_ram.py (ghi ro la gia dinh). Thieu job -> synthetic_fill (nhan "fill", duration 3s),
      bao cao ty le pha tron. Khong claim ket qua Philly truoc khi D4 co evidence.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from ..contracts.config import ExperimentConfig
from ..contracts.workload_file import JobRecord, WorkloadHeader


def inspect_trace_schema(raw_path: str | Path) -> Dict[str, object]:
    raise NotImplementedError("TODO(C6) T6.1")


def preprocess_philly(raw_path: str | Path, cfg: ExperimentConfig, *, seed: int, n_jobs: int,
                      workload_id: str) -> Tuple[WorkloadHeader, List[JobRecord]]:
    raise NotImplementedError("TODO(C6) T6.1")
