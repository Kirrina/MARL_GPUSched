"""Cum 1 - T1.2 | Event heap + Execution Manager | Cam nang: phieu A2 (phan heap) | Spec: D07, D08 | Test: TST12 (muc don vi)

Da trien khai:
  - ScheduledEvent sap theo (time, priority, seq): COMPLETE (0) truoc ARRIVAL (1) cung timestamp; seq tang don dieu
      de tai lap khi hoa.
  - EventQueue.pop_batch(): lay TOAN BO event cua timestamp nho nhat (da sap: moi COMPLETE roi moi ARRIVAL).
  - ExecutionManager.start(job, k, n, now): goi ResourceModel.allocate, day COMPLETE tai now + job.duration.
  - ExecutionManager.finish(event): ResourceModel.release dung mot lan; tra (k, n, gpu_free_after) de ghi C3 COMPLETE.
  - Ho tro deepcopy cho clone o Cum 3.

Theo D07, duration chi dung de lap lich hoan thanh va khong dua vao DecisionPoint.
"""


from __future__ import annotations

import heapq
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
        event = ScheduledEvent(
            time = time,
            priority = priority,
            seq = self._seq,
            job_id = job_id,
        )
        heapq.heappush(self._heap, event)
        self._seq += 1
        return event

    def peek_time(self) -> Optional[float]:
        if not self._heap:
            return None
        return self._heap[0].time

    def pop_batch(self) -> List[ScheduledEvent]:
        batch: List[ScheduledEvent] = []
        first_time = self.peek_time()

        while self._heap and self._heap[0].time == first_time:
            batch.append(heapq.heappop(self._heap))

        return batch 

    def __len__(self) -> int:
        return len(self._heap)


class ExecutionManager:
    def __init__(self, model: ResourceModel, events: EventQueue):
        self.model, self.events = model, events

    def start(self, job: Job, k: int, n: int, now: float) -> float:
        self.model.allocate(job, k, n)

        completion_time = now + job.duration
        self.events.push(completion_time, EventPriority.COMPLETE, job.job_id)
        return completion_time

    def finish(self, event: ScheduledEvent) -> Tuple[int, int, int]:
        if event.priority != EventPriority.COMPLETE:
            raise ValueError("finish() requires a COMPLETE event")

        k,n = self.model.release(event.job_id)
        gpu_free_after = self.model.clusters[k].nodes[n].gpu_free
        return k, n, gpu_free_after
