"""I1 / I2 - Giao dien Simulator va Scheduler.

Simulator THU DONG (chi chay khi duoc hoi); phia Learning CHU DONG (vong lap goi cac ham duoi).
MARL va 4 baseline dung chung Scheduler. Moi scheduler chay tren simulator instance DOC LAP (I4).
"""
from __future__ import annotations

from typing import Protocol, Sequence, Union, runtime_checkable

from .decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from .workload_file import JobRecord


@runtime_checkable
class Scheduler(Protocol):
    name: str

    def reset(self, seed: int) -> None:
        """Goi truoc moi episode (dat lai RNG/con tro round-robin...)."""

    def select_action(self, decision: DecisionPoint) -> SchedulingAction:
        """MANAGEMENT -> SELECT_CLUSTER;  CLUSTER -> ALLOCATE hoac FORWARD."""


@runtime_checkable
class SimulatorAPI(Protocol):
    is_shadow: bool    # True neu day la ban clone (Quyet dinh 2)

    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None: ...

    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        """Chay event (completion, arrival, queue sweep, Gate) toi DecisionPoint ke tiep hoac Terminal.
        Gate-only event KHONG sinh DecisionPoint."""

    def apply_action(self, action: SchedulingAction) -> PlacementResult:
        """Action sai mask -> status INVALID, KHONG doi trang thai."""

    def clone(self) -> "SimulatorAPI":
        """Quyet dinh 2 - Shadow Simulator. Bat buoc:
        (1) deep copy TOAN BO: tai nguyen, queue, event heap, clock, EMA/p~, bo dem defer/retry,
            attempt dang do, trang thai Gate/PRIORITY_LOCK, VA trang thai RNG;
        (2) khong chia se mutable state voi ban that (job list chi doc co the chia se);
        (3) ban clone co is_shadow=True, KHONG ghi Event Log (NullEventLog), khong doi bo dem episode;
        (4) chay ban clone khong duoc lam thay doi ban that."""

    def state_fingerprint(self) -> str:
        """Hash on dinh cua toan bo trang thai mo phong (khong gom log/IO). Dung de test clone."""
