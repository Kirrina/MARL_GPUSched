"""Cum 0 - T0.4 | FakeEventLog (mock phia Environment cho Evaluator) | Test: tests/eval/test_fake_event_log.py

TODO(C0):
  [ ] Sinh Event Log C3 hop le cho MOT kich ban nho tinh tay duoc (vd 1 cluster-node, 3 job, co DEFER va
      SELECT_CLUSTER co n_g/n_blocked/ratio, mot ban ghi n_g = 0 -> ratio None).
  [ ] Kem gia tri ky vong tinh tay (utilization, B4 time-average, waiting) de Cum 4 dung lam test cho metrics.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..contracts.enums import EventType
from ..contracts.event_log import EventRecord
from ..contracts.workload_file import JobRecord


def make_fake_scenario() -> Tuple[List[JobRecord], List[EventRecord], Dict[str, float]]:
    """Tra ve (jobs C1, records C3, expected_metrics tinh tay)."""
    """Kịch bản 1 cluster, 2 node, mỗi node 4 GPU, từ 0 đến 4 giây.

    Utilization = (8*2 + 6*1 + 2*1) / (8*4) = 3/4.
    B4 trung bình = (0*2 + 1*1 + (1/3)*1) / 4 = 1/3.
    Thời gian chờ trung bình = (0 + 0 + 1) / 3 = 1/3 giây.
    Pooled blocked ratio = 0 / (2 + 1 + 1) = 0.
    """

    jobs = [
        JobRecord(job_id=1, arrival_time=0.0, gpu_req=4, cpu_req=4, ram_req=16, duration=2.0),
        JobRecord(job_id=2, arrival_time=0.0, gpu_req=4, cpu_req=4, ram_req=16, duration=3.0),
        JobRecord(job_id=3, arrival_time=1.0, gpu_req=2, cpu_req=4, ram_req=16, duration=2.0),
    ]

    records = [
        EventRecord(0.0, EventType.ARRIVAL, job_id=1),
        EventRecord(0.0, EventType.ARRIVAL, job_id=2),
        EventRecord(0.0, EventType.SELECT_CLUSTER, job_id=1, cluster=0,
                    n_g=2, n_blocked=0, cpu_ram_blocked_ratio=0.0),
        EventRecord(0.0, EventType.ALLOCATE, job_id=1, cluster=0, node=0, gpu_free_after=0),
        EventRecord(0.0, EventType.SELECT_CLUSTER, job_id=2, cluster=0,
                    n_g=1, n_blocked=0, cpu_ram_blocked_ratio=0.0),
        EventRecord(0.0, EventType.ALLOCATE, job_id=2, cluster=0, node=1, gpu_free_after=0),

        EventRecord(1.0, EventType.ARRIVAL, job_id=3),
        EventRecord(1.0, EventType.DEFER, job_id=3, defer_count=1,
                    n_g=0, n_blocked=0, cpu_ram_blocked_ratio=None),

        EventRecord(2.0, EventType.COMPLETE, job_id=1, cluster=0, node=0, gpu_free_after=4),
        EventRecord(2.0, EventType.SELECT_CLUSTER, job_id=3, cluster=0,
                    n_g=1, n_blocked=0, cpu_ram_blocked_ratio=0.0),
        EventRecord(2.0, EventType.ALLOCATE, job_id=3, cluster=0, node=0, gpu_free_after=2),

        EventRecord(3.0, EventType.COMPLETE, job_id=2, cluster=0, node=1, gpu_free_after=4),
        EventRecord(4.0, EventType.COMPLETE, job_id=3, cluster=0, node=0, gpu_free_after=4),
    ]

    expected_metrics = {
        "gpu_utilization_time_avg": 0.75,
        "b4_time_avg": 1 / 3,
        "waiting_mean": 1 / 3,
        "pooled_blocked_ratio": 0.0,
    }

    return jobs, records, expected_metrics
