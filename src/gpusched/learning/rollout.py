"""Cum 3 - T3.4 | Transition, JobTrajectory, hai on-policy buffer, n-step | Cam nang: phieu B3b | Spec: TR02-TR08, 6.1
Test: TST13 (tren FakeEnvironment), TST14 (discount + terminal)

Moi attempt dong sau ALLOCATE va gop mot transition Management cung cac
transition Cluster vao hai buffer rieng. Discount trong attempt la gamma_job.
Discount giua cac attempt la gamma_global. N-step tinh theo so attempt,
dung tai terminal va bootstrap khi cham ranh gioi batch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

from ..contracts.enums import PolicyId
from ..contracts.config import RewardConfig
from ..contracts.decision import PlacementResult
from .rewards import cluster_allocate_reward, management_reward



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


def close_job_trajectory(traj: JobTrajectory, allocate_result: PlacementResult, reward_cfg: RewardConfig) -> None:
    if traj.closed:
        raise ValueError("Trajectory is already closed")
    if traj.management is None or not traj.cluster_steps:
        raise ValueError("Trajectory requires Management and ALLOCATE transitions")
    if (allocate_result.job_id, allocate_result.attempt_id) != (traj.job_id, traj.attempt_id):
        raise ValueError("Placement result belongs to different trajectory")
    if not allocate_result.attempt_closed:
        raise ValueError("Placement result must close the attempt")

    reward_m = management_reward(allocate_result, reward_cfg)
    reward_c = cluster_allocate_reward(allocate_result)

    traj.management.reward = reward_m
    traj.cluster_steps[-1].reward = reward_c
    traj.closed = True


def append_completed_trajectory(traj: JobTrajectory, management: ManagementRollout,
                                cluster: ClusterRollout, reward_cfg: RewardConfig) -> None:
    management_step = traj.management
    if not traj.closed or management_step is None or not traj.cluster_steps:
        raise ValueError("Rollout requires a completed trajectory")
    if management_step.reward is None or any(step.reward is None for step in traj.cluster_steps):
        raise ValueError("All transitions must have a reward")

    management_step.discount_to_next = reward_cfg.gamma_global
    for step in traj.cluster_steps[:-1]:
        step.discount_to_next = reward_cfg.gamma_job
    traj.cluster_steps[-1].discount_to_next = reward_cfg.gamma_global

    management.transitions.append(management_step)
    cluster.transitions.extend(traj.cluster_steps)


def n_step_targets(rewards: Sequence[float], discounts: Sequence[float], dones: Sequence[bool],
                   values: Sequence[float], bootstrap: float, n: int) -> List[float]:
    count = len(rewards)
    if n < 1:
        raise ValueError("n must be positive")
    if not(len(discounts) == len(dones) == len(values) == count):
        raise ValueError("Rewards, discounts, dones and values must have the same length")

    targets = []
    for start in range(count):
        target = 0.0
        weight = 1.0
        macro_steps = 0
        next_index = start

        while next_index < count and macro_steps < n:
            index = next_index
            next_index += 1
            target += weight * rewards[index]

            if dones[index]:
                break

            discount = discounts[index]
            weight *= discount

            if discount < 1.0:
                macro_steps += 1

        if not dones[next_index - 1]:
            next_value = values[next_index] if next_index < count else bootstrap
            target += weight*next_value

        targets.append(target)

    return targets
