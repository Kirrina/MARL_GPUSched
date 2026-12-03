"""Cum 1 - T1.4 | Reward tu FACTS (Quyet dinh 1) | Cam nang: phieu B3a | Spec: RWD01-RWD06 | Test: QD1
Ham thuan, khong torch. CHI doc PlacementResult (placement_cost do simulator tinh) + RewardConfig; KHONG tinh lai F/L/C.

Da trien khai:
  - management_reward: R_M = -C_final - lambda_m * 1(final_cluster != initial_cluster). Chi goi sau ALLOCATE.
  - cluster_allocate_reward: R_C = -placement_cost (C tuyet doi, khong dung C*).
  - cluster_forward_reward: m = forward_index (>= 1); forced: -beta*(b^(m-1) - 1); proactive: -beta*b^(m-1).
  - requeue_penalty: -rho / -rho_m (co test cong thuc, chua kich hoat trong V1).
  - Sai loai PlacementResult (vd management_reward tren FORWARD) => ValueError.
Vi du (cam nang A.11): C=0.2, init 0, final 1, lambda_m=0.1 => R_M=-0.3, R_C=-0.2; beta=0.05,b=2: forced m=1 -> 0, proactive m=2 -> -0.1.
"""
from __future__ import annotations

from ..contracts.config import RewardConfig
from ..contracts.decision import PlacementResult
from ..contracts.enums import ActionType, PlacementStatus


def management_reward(result: PlacementResult, cfg: RewardConfig) -> float:
    if result.kind != ActionType.ALLOCATE or result.status != PlacementStatus.OK:
        raise ValueError("Management reward requires a successful ALLOCATE")

    if(
        result.placement_cost is None
        or result.initial_cluster is None
        or result.final_cluster is None
    ):
        raise ValueError("ALLOCATE result is missing cost of cluster information")

    penalty = cfg.lambda_m if result.final_cluster != result.initial_cluster else 0.0
    return -result.placement_cost - penalty


def cluster_allocate_reward(result: PlacementResult) -> float:
    if result.kind != ActionType.ALLOCATE or result.status != PlacementStatus.OK:
        raise ValueError("Cluster allocate reward requires a successful ALLOCATE")

    if result.placement_cost is None:
        raise ValueError("ALLOCATE result is missing placement_cost")

    return -result.placement_cost


def cluster_forward_reward(result: PlacementResult, cfg: RewardConfig) -> float:
    if result.kind != ActionType.FORWARD or result.status != PlacementStatus.OK:
        raise ValueError("Cluster forward reward requires a successful FORWARD")

    index = result.forward_index
    if index is None or index < 1 or result.is_forced is None:
        raise ValueError("FORWARD result is missing a valid index or forced flag")

    factor = cfg.b ** (index - 1)
    if result.is_forced:
        factor -= 1

    return -cfg.beta * factor


def requeue_penalty(cfg: RewardConfig, management: bool) -> float:
    return -cfg.rho_m if management else -cfg.rho
