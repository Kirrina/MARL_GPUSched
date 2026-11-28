"""Cum 1 - T1.4 | Reward tu FACTS (Quyet dinh 1) | Cam nang: phieu B3a | Spec: RWD01-RWD06 | Test: QD1
Ham thuan, khong torch. CHI doc PlacementResult (placement_cost do simulator tinh) + RewardConfig; KHONG tinh lai F/L/C.

TODO(C1):
  [ ] management_reward: R_M = -C_final - lambda_m * 1(final_cluster != initial_cluster). Chi goi sau ALLOCATE.
  [ ] cluster_allocate_reward: R_C = -placement_cost (C tuyet doi, khong dung C*).
  [ ] cluster_forward_reward: m = forward_index (>= 1); forced: -beta*(b^(m-1) - 1); proactive: -beta*b^(m-1).
  [ ] requeue_penalty: -rho / -rho_m (DORMANT V1: viet + test nhung khong kich hoat).
  [ ] Sai loai PlacementResult (vd management_reward tren FORWARD) => ValueError.
Vi du (cam nang A.11): C=0.2, init 0, final 1, lambda_m=0.1 => R_M=-0.3, R_C=-0.2; beta=0.05,b=2: forced m=1 -> 0, proactive m=2 -> -0.1.
"""
from __future__ import annotations

from ..contracts.config import RewardConfig
from ..contracts.decision import PlacementResult


def management_reward(result: PlacementResult, cfg: RewardConfig) -> float:
    raise NotImplementedError("TODO(C1) T1.4")


def cluster_allocate_reward(result: PlacementResult) -> float:
    raise NotImplementedError("TODO(C1) T1.4")


def cluster_forward_reward(result: PlacementResult, cfg: RewardConfig) -> float:
    raise NotImplementedError("TODO(C1) T1.4")


def requeue_penalty(cfg: RewardConfig, management: bool) -> float:
    raise NotImplementedError("TODO(C1) T1.4")
