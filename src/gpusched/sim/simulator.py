"""Cum 3 - T3.2, T3.3 | EventSimulator (implements contracts.protocols.SimulatorAPI) | Cam nang: phieu A2, A3
Spec: A01-A04, D08, D09, TR01 | Test: TST03, TST12 (tich hop), TST21, TST22, chay het mot episode

T3.2 - vong dieu khien (TODO(C3)):
  [ ] reset(jobs, episode_id): JobRecord -> Job; ResourceModel, EventQueue (ARRIVAL), QueueController, Cost, clock = 0.
  [ ] run_until_next_decision(): moi timestamp: tat ca COMPLETE -> tat ca ARRIVAL (EMA chi o day) -> MOT sweep (D08).
      Trong sweep: Gate False -> report INELIGIBLE (khong DecisionPoint, khong transition); Gate True -> mo attempt,
      snapshot p_tilde, tra DecisionPoint(MANAGEMENT). Het event + queue rong (hoac chi con UNSCHEDULABLE) -> Terminal.
  [ ] apply_action(): uy quyen sim/attempt.py; ALLOCATE hop le -> ExecutionManager.start; tiep tuc sweep dang do.
  [ ] Ghi C3: ARRIVAL, DEFER, PRIORITY_LOCK_*, UNSCHEDULABLE, SELECT_CLUSTER, FORWARD, ALLOCATE, COMPLETE
      (gpu_free_after; n_g/n_blocked/ratio tren DEFER va SELECT_CLUSTER - QD3).
T3.3 - clone (TODO(C3)):
  [ ] clone(): deepcopy TOAN BO (tai nguyen, heap+seq, queue+snapshot cursor+lock, EMA/p_tilde, attempt, clock, RNG);
      ban clone is_shadow=True, event log = NullEventLog; job list frozen co the chia se.
  [ ] state_fingerprint(): sha256 on dinh cua trang thai mo phong (khong gom log).
  [ ] contracts.clone_check.check_clone_contract(EventSimulator, FirstFit, jobs) == [] (TST21/22).
"""
from __future__ import annotations

from typing import Sequence, Union

from ..contracts.config import ExperimentConfig
from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from ..contracts.workload_file import JobRecord


class EventSimulator:
    def __init__(self, cfg: ExperimentConfig, event_log=None):
        self.cfg = cfg
        self.is_shadow = False
        self.event_log = event_log

    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None:
        raise NotImplementedError("TODO(C3) T3.2")

    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        raise NotImplementedError("TODO(C3) T3.2")

    def apply_action(self, action: SchedulingAction) -> PlacementResult:
        raise NotImplementedError("TODO(C3) T3.2")

    def clone(self) -> "EventSimulator":
        raise NotImplementedError("TODO(C3) T3.3")

    def state_fingerprint(self) -> str:
        raise NotImplementedError("TODO(C3) T3.3")
