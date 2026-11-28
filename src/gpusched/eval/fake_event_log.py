"""Cum 0 - T0.4 | FakeEventLog (mock phia Environment cho Evaluator) | Test: tests/eval/test_fake_event_log.py

TODO(C0):
  [ ] Sinh Event Log C3 hop le cho MOT kich ban nho tinh tay duoc (vd 1 cluster-node, 3 job, co DEFER va
      SELECT_CLUSTER co n_g/n_blocked/ratio, mot ban ghi n_g = 0 -> ratio None).
  [ ] Kem gia tri ky vong tinh tay (utilization, B4 time-average, waiting) de Cum 4 dung lam test cho metrics.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..contracts.event_log import EventRecord
from ..contracts.workload_file import JobRecord


def make_fake_scenario() -> Tuple[List[JobRecord], List[EventRecord], Dict[str, float]]:
    """Tra ve (jobs C1, records C3, expected_metrics tinh tay)."""
    raise NotImplementedError("TODO(C0) T0.4")
