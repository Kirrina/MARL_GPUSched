"""Vong lap dieu khien CHUNG (A dung cho baseline, B dung cho MARL/eval) de hai ben goi giong het nhau."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

from .decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from .enums import PlacementStatus
from .protocols import Scheduler, SimulatorAPI

StepCallback = Callable[[DecisionPoint, SchedulingAction, PlacementResult], None]


class InvalidActionError(RuntimeError):
    pass


def run_episode(sim: SimulatorAPI, scheduler: Scheduler, on_step: Optional[StepCallback] = None,
                max_steps: int = 10_000_000) -> Tuple[Terminal, int]:
    steps = 0
    out = sim.run_until_next_decision()
    while isinstance(out, DecisionPoint):
        action = scheduler.select_action(out)
        result = sim.apply_action(action)
        if result.status == PlacementStatus.INVALID:
            raise InvalidActionError(f"{scheduler.name}: action {action} sai mask: {result.error}")
        if on_step is not None:
            on_step(out, action, result)
        steps += 1
        if steps > max_steps:
            raise RuntimeError("vuot max_steps - nghi vong lap vo han")
        out = sim.run_until_next_decision()
    return out, steps
