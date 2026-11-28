"""Cum 2 - T2.2 | ObservationBuilder -> DecisionPoint C2 | Cam nang: phieu A4.2 | Spec: MASK01-06 | Test: TST04, golden F1-F6
Ket qua PHAI qua contracts.validators.check_decision_point va trung contracts/examples.py o trang thai tuong ung.

TODO(C2):
  [ ] build_management(...): management_mask = [True]*K (MASK01, KHONG mask cluster thieu cho cuc bo);
      job_features [3], node_features [K][M][4], cluster_stats [K][10], p_tilde (snapshot cua attempt), eligible_nodes [K][M].
  [ ] build_cluster(..., current, visited, forward_count): q_j = forward_count/(K-1); visited_flags (khac v_eligible!);
      alloc_mask = eligible_nodes[current] (MASK02); alloc_delta_f = dF_hat, 0 tai node khong hop le;
      forward_mask: khac current, chua tham, co node hop le (MASK03).
  [ ] KHONG dua duration / remaining time / completion tuong lai vao observation (D07).
  [ ] Khong cache stale: moi lan build doc trang thai model hien tai.
"""
from __future__ import annotations

from typing import List, Sequence

from ..contracts.config import EnvironmentConfig, FragmentationConfig
from ..contracts.decision import DecisionPoint
from ..contracts.env_schema import Job
from .cost import CostFeatureCalculator, Costs
from .models import ResourceModel


class ObservationBuilder:
    def __init__(self, env: EnvironmentConfig, frag: FragmentationConfig, cost: CostFeatureCalculator):
        self.env, self.frag, self.cost = env, frag, cost

    def build_management(self, model: ResourceModel, job: Job, p_tilde: Sequence[float], cands: Costs,
                         *, episode_id: int, attempt_id: int, sim_time: float) -> DecisionPoint:
        raise NotImplementedError("TODO(C2) T2.2")

    def build_cluster(self, model: ResourceModel, job: Job, p_tilde: Sequence[float], cands: Costs,
                      *, current: int, visited: List[bool], forward_count: int,
                      episode_id: int, attempt_id: int, sim_time: float) -> DecisionPoint:
        raise NotImplementedError("TODO(C2) T2.2")
