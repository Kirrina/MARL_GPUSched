"""I3 Environment schema: Job, Node, Cluster, QueueState.

CHI dinh nghia du lieu + kiem tra don gian. Logic THAY DOI trang thai (allocate/release) thuoc
sim/models.py (Cum 1) - simulator la nguon duy nhat duoc sua tai nguyen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .enums import JobStatus
from .workload_file import JobRecord


@dataclass
class Job:
    job_id: int
    arrival_time: float
    gpu_req: int
    cpu_req: int
    ram_req: int
    duration: float                 # AN voi RL (D07)
    source_label: str = "synthetic"
    status: JobStatus = JobStatus.WAITING
    defer_count: int = 0            # so lan Gate/queue day xuong cuoi hang
    retry_count: int = 0            # so lan RL attempt that bai (dormant o V1)

    @classmethod
    def from_record(cls, r: JobRecord) -> "Job":
        return cls(r.job_id, r.arrival_time, r.gpu_req, r.cpu_req, r.ram_req, r.duration, r.source_label)


@dataclass
class Node:
    cluster_id: int
    node_id: int
    gpu_capacity: int
    cpu_capacity: int
    ram_capacity: int
    gpu_free: int
    cpu_free: int
    ram_free: int
    running_jobs: int = 0

    def can_fit(self, job: Job) -> bool:
        """Dieu kien hop le (spec 3.2): du CA GPU, CPU, RAM tren cung MOT node."""
        return (self.gpu_free >= job.gpu_req and self.cpu_free >= job.cpu_req
                and self.ram_free >= job.ram_req)


@dataclass
class Cluster:
    cluster_id: int
    nodes: List[Node]

    @property
    def gpu_total(self) -> int:
        return sum(n.gpu_capacity for n in self.nodes)

    @property
    def gpu_free(self) -> int:
        return sum(n.gpu_free for n in self.nodes)

    @property
    def utilization(self) -> float:
        return 1.0 - self.gpu_free / self.gpu_total


@dataclass
class QueueState:
    order: List[int] = field(default_factory=list)            # job_id theo thu tu hang doi
    priority_lock_job_id: Optional[int] = None                # PRIORITY_LOCK (Q07)
