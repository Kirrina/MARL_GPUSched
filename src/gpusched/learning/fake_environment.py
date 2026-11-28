"""Cum 0 - T0.3 | FakeEnvironment (mock phia Environment) | Cam nang: B2 "chay tren fake" | Test: tests/learning/test_fake_environment.py
Cho phia Learning lam viec (Cum 1-3) khi simulator that chua co. Implement contracts.protocols.SimulatorAPI.

TODO(C0):
  [ ] Sinh chuoi MANAGEMENT -> CLUSTER* (co ca Forward forced/proactive) -> ALLOCATE dung state machine, dung RNG rieng.
  [ ] DecisionPoint ngau nhien hoa tu contracts.examples nhung qua check_decision_point (eligible/visited/mask nhat quan,
      co cluster khong eligible voi C* = C_STAR_SENTINEL).
  [ ] PlacementResult nhat quan (forward_index, is_forced, placement_cost, initial/final cluster, job_id, attempt_id).
  [ ] clone() / state_fingerprint() dung hop dong (check_clone_contract tra []). Mau: tests/contracts/fake_sim.py.
"""
from __future__ import annotations

from typing import Sequence, Union

from ..contracts.config import ExperimentConfig
from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from ..contracts.workload_file import JobRecord


class FakeEnvironment:
    def __init__(self, cfg: ExperimentConfig, seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.is_shadow = False

    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None:
        raise NotImplementedError("TODO(C0) T0.3")

    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        raise NotImplementedError("TODO(C0) T0.3")

    def apply_action(self, action: SchedulingAction) -> PlacementResult:
        raise NotImplementedError("TODO(C0) T0.3")

    def clone(self) -> "FakeEnvironment":
        raise NotImplementedError("TODO(C0) T0.3")

    def state_fingerprint(self) -> str:
        raise NotImplementedError("TODO(C0) T0.3")
