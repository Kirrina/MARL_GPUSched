"""Cum 2 - T2.3 | ManagementGate + QueueController | Spec Q01-Q10, D05, D09

  - Gate kiem tra node du tai nguyen hien tai va nhan dien job vuot suc chua node trong.
  - begin_sweep() chup thu tu queue va uu tien job dang khoa. next_job() doc moi ID mot lan.
  - report() bo job da cap phat hoac UNSCHEDULABLE khoi queue. Job tam thieu tai nguyen duoc
    day xuong cuoi hang khi con job khac. Den nguong defer thi job duoc khoa o dau hang.
  - Luot quet dung khi job thieu tai nguyen dang bi khoa hoac la job duy nhat trong queue.
    Gate-defer chi dem defer_count. Simulator dieu phoi luot quet theo timestamp.
  - report() tra EventRecord kem thong ke queue. waiting_gpu_reqs() cap dau vao cho p^Q.

Test don vi gom TST03, TST09, TST10 va TST11.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from ..contracts.config import EnvironmentConfig
from ..contracts.env_schema import Job, QueueState
from ..contracts.event_log import EventRecord
from ..contracts.enums import EventType, JobStatus
from .models import ResourceModel


class Outcome(str, Enum):
    ALLOCATED = "allocated"
    INELIGIBLE = "ineligible"
    UNSCHEDULABLE = "unschedulable"


class ManagementGate:
    @staticmethod
    def globally_eligible(model: ResourceModel, job: Job) -> bool:
        eligible = model.eligible_nodes(job)
        return any(any(cluster_mask) for cluster_mask in eligible)

    @staticmethod
    def impossible_even_when_empty(model: ResourceModel, job: Job) -> bool:
        return not model.can_ever_fit(job)


class QueueController:
    def __init__(self, env: EnvironmentConfig, jobs: Dict[int, Job]):
        self.env, self.jobs = env, jobs
        self._sweep_order: List[int] = []
        self._sweep_index = 0
        self.state = QueueState()

    def enqueue(self, job_id: int) -> None:
        if job_id not in self.jobs:
            raise ValueError(f"Unknown job ID: {job_id}")
        if job_id in self.state.order:
            raise ValueError(f"Job {job_id} is already queued")

        self.state.order.append(job_id)

    def begin_sweep(self) -> None:
        self._sweep_order = self.state.order.copy()
        self._sweep_index = 0

        locked_job_id = self.state.priority_lock_job_id
        if locked_job_id is not None:
            self._sweep_order.remove(locked_job_id)
            self._sweep_order.insert(0, locked_job_id)

    def next_job(self) -> Optional[int]:
        while self._sweep_index < len(self._sweep_order):
            job_id = self._sweep_order[self._sweep_index]
            self._sweep_index += 1

            if job_id in self.state.order:
                return job_id

        return None

    def report(self, job_id: int, outcome: Outcome, now: float) -> List[EventRecord]:
        order = self.state.order
        if job_id not in order:
            raise ValueError(f"job {job_id} is not queued")

        job = self.jobs[job_id]
        is_locked =  self.state.priority_lock_job_id == job_id

        if outcome in (Outcome.ALLOCATED, Outcome.UNSCHEDULABLE):
            order.remove(job_id)
            events: List[EventRecord] = []

            if outcome == Outcome.UNSCHEDULABLE:
                job.status = JobStatus.UNSCHEDULABLE
                events.append(self._queue_event(EventType.UNSCHEDULABLE, job, now))

            if is_locked:
                self.state.priority_lock_job_id = None
                events.append(self._queue_event(EventType.PRIORITY_LOCK_OFF, job, now))

            return events

        if outcome != Outcome.INELIGIBLE:
            raise ValueError(f"Unknown queue outcome: {outcome}")

        if is_locked or len(order) == 1:
            self._sweep_index = len(self._sweep_order)
            return []

        job.defer_count += 1
        order.remove(job_id)

        if job.defer_count < self.env.max_defer:
            order.append(job_id)
            return [self._queue_event(EventType.DEFER, job, now)]

        order.insert(0, job_id)
        self.state.priority_lock_job_id = job.job_id
        self._sweep_index = len(self._sweep_order)

        return [
            self._queue_event(EventType.DEFER, job, now),
            self._queue_event(EventType.PRIORITY_LOCK_ON, job, now)
        ]


    def waiting_gpu_reqs(self, exclude: Optional[int] = None) -> List[int]:
        return [
            self.jobs[job_id].gpu_req
            for job_id in self.state.order
            if job_id != exclude
        ]

    def requeue_attempt(self, job_id: int) -> bool:
        """Return whether a failed scheduling attempt may retry at a later sweep."""
        order = self.state.order
        if job_id not in order:
            raise ValueError(f"job {job_id} is not queued")

        job = self.jobs[job_id]
        job.retry_count += 1
        job.status = JobStatus.WAITING
        if job.retry_count >= self.env.max_retry:
            return False

        if self.state.priority_lock_job_id == job_id:
            self._sweep_index = len(self._sweep_order)
        else:
            order.remove(job_id)
            order.append(job_id)
        return True

    def _queue_event(self, event_type: EventType, job: Job, now: float) -> EventRecord:
        demands = self.waiting_gpu_reqs()
        return EventRecord(
            time = now,
            event_type = event_type,
            job_id = job.job_id,
            queue_len = len(demands),
            queue_len_by_gpu = tuple(demands.count(gpu) for gpu in (1, 2, 4)),
            defer_count = job.defer_count,
        )
