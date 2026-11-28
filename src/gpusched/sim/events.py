"""Cum 1 - T1.2 | Event heap + Execution Manager | Cam nang: phieu A2 (phan heap) | Spec: D07, D08 | Test: TST12 (muc don vi)

TODO(C1):
  [ ] ScheduledEvent sap theo (time, priority, seq): COMPLETE (0) truoc ARRIVAL (1) cung timestamp; seq tang don dieu
      de tai lap khi hoa.
  [ ] EventQueue.pop_batch(): lay TOAN BO event cua timestamp nho nhat (da sap: moi COMPLETE roi moi ARRIVAL).
  [ ] ExecutionManager.start(job, k, n, now): goi ResourceModel.allocate, day COMPLETE tai now + job.duration.
  [ ] ExecutionManager.finish(event): ResourceModel.release dung mot lan; tra (k, n, gpu_free_after) de ghi C3 COMPLETE.
  [ ] duration CHI duoc dung o day (D07), khong bao gio dua vao DecisionPoint.
  [ ] Deepcopy duoc (clone, Cum 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Tuple

from ..contracts.env_schema import Job
from .models import ResourceModel


class EventPriority(IntEnum):
    COMPLETE = 0
    ARRIVAL = 1


@dataclass(order=True, frozen=True)
class ScheduledEvent:
    time: float
    priority: EventPriority
    seq: int
    job_id: int = field(compare=False)


class EventQueue:
    def __init__(self) -> None:
        self._heap: List[ScheduledEvent] = []
        self._seq = 0

    def push(self, time: float, priority: EventPriority, job_id: int) -> ScheduledEvent:
        raise NotImplementedError("TODO(C1) T1.2")

    def peek_time(self) -> Optional[float]:
        raise NotImplementedError("TODO(C1) T1.2")

    def pop_batch(self) -> List[ScheduledEvent]:
        raise NotImplementedError("TODO(C1) T1.2")

    def __len__(self) -> int:
        return len(self._heap)


class ExecutionManager:
    def __init__(self, model: ResourceModel, events: EventQueue):
        self.model, self.events = model, events

    def start(self, job: Job, k: int, n: int, now: float) -> float:
        """Tra ve thoi diem completion = now + job.duration."""
        raise NotImplementedError("TODO(C1) T1.2")

    def finish(self, event: ScheduledEvent) -> Tuple[int, int, int]:
        """Tra ve (cluster, node, gpu_free_after)."""
        raise NotImplementedError("TODO(C1) T1.2")
