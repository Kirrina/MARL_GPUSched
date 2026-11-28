"""Cum 2 - T2.3 | ManagementGate + QueueController | Cam nang: phieu A3 (phan queue) | Spec: Q01-Q10, D05, D09, muc 5.1
Test: TST03 (muc don vi), TST09, TST10, TST11, TST19

Logic THUAN tren QueueState + ResourceModel, chua can simulator -> test doc lap duoc.
TODO(C2):
  [ ] ManagementGate.globally_eligible(model, job): co it nhat 1 node du GPU+CPU+RAM (khong goi RL neu False).
  [ ] ManagementGate.impossible_even_when_empty(model, job) -> UNSCHEDULABLE (Q06).
  [ ] QueueController.begin_sweep(): chup snapshot; moi job toi da MOT lan/sweep (D09). Locked job luon xet dau.
  [ ] next_job(): tra job ke tiep can xet hoac None (het snapshot / dang dung sweep).
  [ ] report(job_id, outcome): ALLOCATED | INELIGIBLE | UNSCHEDULABLE. INELIGIBLE: |Q|>1 => tail requeue + defer_count += 1
      (chi khi chuyen that); |Q|==1 => giu, dung sweep (Q03); defer_count >= max_defer => PRIORITY_LOCK o dau, dung sweep (Q04).
      Locked job van INELIGIBLE => dung sweep, KHONG requeue, khong de job sau vuot (Q05).
  [ ] Gate-defer KHONG tang retry_count (Q08). Khong lap lai sweep cung timestamp neu khong co event moi.
  [ ] Tra ve cac EventRecord can ghi (DEFER, PRIORITY_LOCK_ON/OFF, UNSCHEDULABLE) kem queue_len, queue_len_by_gpu.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from ..contracts.config import EnvironmentConfig
from ..contracts.env_schema import Job, QueueState
from ..contracts.event_log import EventRecord
from .models import ResourceModel


class Outcome(str, Enum):
    ALLOCATED = "allocated"
    INELIGIBLE = "ineligible"
    UNSCHEDULABLE = "unschedulable"


class ManagementGate:
    @staticmethod
    def globally_eligible(model: ResourceModel, job: Job) -> bool:
        raise NotImplementedError("TODO(C2) T2.3")

    @staticmethod
    def impossible_even_when_empty(model: ResourceModel, job: Job) -> bool:
        raise NotImplementedError("TODO(C2) T2.3")


class QueueController:
    def __init__(self, env: EnvironmentConfig, jobs: Dict[int, Job]):
        self.env, self.jobs = env, jobs
        self.state = QueueState()

    def enqueue(self, job_id: int) -> None:
        raise NotImplementedError("TODO(C2) T2.3")

    def begin_sweep(self) -> None:
        raise NotImplementedError("TODO(C2) T2.3")

    def next_job(self) -> Optional[int]:
        raise NotImplementedError("TODO(C2) T2.3")

    def report(self, job_id: int, outcome: Outcome, now: float) -> List[EventRecord]:
        raise NotImplementedError("TODO(C2) T2.3")

    def waiting_gpu_reqs(self, exclude: Optional[int] = None) -> List[int]:
        """GPU demand cua job dang cho (bo job dang xet) - dau vao p^Q (F02)."""
        raise NotImplementedError("TODO(C2) T2.3")
