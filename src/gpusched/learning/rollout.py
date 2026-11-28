"""Cum 3 - T3.4 | Transition, JobTrajectory, hai on-policy buffer, n-step | Cam nang: phieu B3b | Spec: TR02-TR08, 6.1
Test: TST13 (tren FakeEnvironment), TST14 (discount + terminal)

TODO(C3):
  [ ] JobTrajectory theo attempt_id: 1 Management step + cac Cluster step (Forward* + Allocate); chi DONG sau ALLOCATE
      (luc do moi co R_M). Gate-only/DEFER khong tao transition (Q10).
  [ ] ManagementRollout: 1 transition / attempt; ClusterRollout: 1..K transition / attempt. Batch dem bang so attempt
      HOAN CHINH (rollout_macro_batch), khong cat ngang Forward. clear() sau update; KHONG replay.
  [ ] discount_to_next: Cluster Forward -> buoc ke cung job = gamma_job (1.0); sang job ke = gamma_global;
      Management giua attempt = gamma_global.
  [ ] n_step_targets(rewards, discounts, dones, values, bootstrap, n): TR08; cat tai done; terminal => bootstrap 0;
      batch boundary KHONG phai terminal. Advantage = G - V(s) cu.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

from ..contracts.enums import PolicyId


@dataclass
class Transition:
    policy_id: PolicyId
    episode_id: int
    attempt_id: int
    job_id: int
    actor_observation: Any
    critic_state: Any
    action_mask: List[bool]
    action: int
    log_prob: float
    value_pred: float
    reward: Optional[float] = None
    discount_to_next: Optional[float] = None
    terminal: bool = False
    truncated: bool = False


@dataclass
class JobTrajectory:
    episode_id: int
    attempt_id: int
    job_id: int
    management: Optional[Transition] = None
    cluster_steps: List[Transition] = field(default_factory=list)
    closed: bool = False


class ManagementRollout:
    def __init__(self) -> None:
        self.transitions: List[Transition] = []

    def clear(self) -> None:
        self.transitions.clear()


class ClusterRollout(ManagementRollout):
    pass


def close_job_trajectory(traj: JobTrajectory, allocate_result, reward_cfg) -> None:
    raise NotImplementedError("TODO(C3) T3.4")


def n_step_targets(rewards: Sequence[float], discounts: Sequence[float], dones: Sequence[bool],
                   values: Sequence[float], bootstrap: float, n: int) -> List[float]:
    raise NotImplementedError("TODO(C3) T3.4")
