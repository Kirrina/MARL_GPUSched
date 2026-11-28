"""Cum 3 - T3.1 | State machine mot scheduling attempt | Cam nang: phieu A3 (attempt) | Spec: D06, MASK02-06, Q07, RWD05
Test: TST05, TST06, TST19. Simulator tra FACTS (PlacementResult), KHONG tra reward (Quyet dinh 1).

TODO(C3):
  [ ] select_cluster(k): initial_cluster = current = k, visited = {k}, forward_count = 0 (reset moi attempt).
  [ ] forward(j, alloc_any): kiem mask; forward_count += 1 (n tu 1); is_forced = not alloc_any (cluster hien tai
      khong co node hop le); visited += j; toi da K-1 (MASK04).
  [ ] allocate(n, cost): facts placement_cost, final_cluster/node, initial_cluster, attempt_closed=True, job_id, attempt_id.
  [ ] Action sai mask (contracts.validators.check_action) => PlacementResult(INVALID), KHONG doi bat ky state nao.
  [ ] Duong requeue an toan RWD05: DORMANT - viet + test rang no KHONG duoc kich hoat (TST19).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction


@dataclass
class AttemptState:
    job_id: int
    attempt_id: int
    p_tilde: Tuple[float, ...]
    initial_cluster: Optional[int] = None
    current_cluster: Optional[int] = None
    visited: List[bool] = field(default_factory=list)
    forward_count: int = 0


def apply(state: AttemptState, decision: DecisionPoint, action: SchedulingAction,
          placement_cost: Optional[float] = None) -> PlacementResult:
    """Ap mot action C2 len AttemptState (khong dong vao tai nguyen; simulator goi ExecutionManager khi ALLOCATE)."""
    raise NotImplementedError("TODO(C3) T3.1")
