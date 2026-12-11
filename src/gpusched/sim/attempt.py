"""Cum 3 - T3.1 | State machine mot scheduling attempt | Cam nang: phieu A3 (attempt) | Spec: D06, MASK02-06, Q07, RWD05
Test: TST05, TST06, TST19. Simulator tra FACTS (PlacementResult), KHONG tra reward (Quyet dinh 1).

SELECT_CLUSTER khoi tao lich su da tham. FORWARD ghi so lan chuyen va ly do forced.
ALLOCATE tra vi tri va cost. check_action kiem mask truoc moi thay doi trang thai.
Simulator xu ly requeue du phong neu attempt khong con action hop le (MASK06, RWD05).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction
from ..contracts.enums import ActionType, PlacementStatus
from ..contracts.validators import check_action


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

    errors  = check_action(decision, action)
    result = PlacementResult(
        status = PlacementStatus.INVALID if errors else PlacementStatus.OK,
        kind = action.action_type,
        job_id=state.job_id,
        attempt_id=state.attempt_id,
    )

    if errors:
        result.error = errors[0]
        return result

    if action.action_type == ActionType.SELECT_CLUSTER:
        cluster = action.cluster
        assert cluster is not None

        state.initial_cluster = cluster
        state.current_cluster = cluster
        state.visited = [False] * len(decision.eligible_nodes)
        state.visited[cluster] = True
        state.forward_count = 0

    elif action.action_type == ActionType.ALLOCATE:
        result.final_cluster = state.current_cluster
        result.final_node = action.node_index
        result.placement_cost = placement_cost
        result.attempt_closed = True

    elif action.action_type == ActionType.FORWARD:
        target = action.cluster
        assert target is not None

        result.is_forced = not any(decision.alloc_mask or [])
        state.current_cluster = target
        state.visited[target] = True
        state.forward_count += 1
        result.forward_index = state.forward_count

    result.initial_cluster = state.initial_cluster
    return result
