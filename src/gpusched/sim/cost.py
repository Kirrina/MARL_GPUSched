"""Cum 2 - T2.1 | CostFeatureCalculator | Cam nang: phieu A4.1 | Spec: F01-F14 | Test: TST07, TST08, golden
BAT BUOC dung contracts/formulas.py (khong viet lai F, dF, L, dL, C).

TODO(C2):
  [ ] EMA p: khoi tao FragmentationConfig.p_init; on_arrival(gpu_req) CHI goi voi job MOI den (khong goi khi requeue).
  [ ] snapshot_p_tilde(queue_gpu_reqs): p^Q tu waiting queue KHONG gom job dang xet; rong => p_tilde = p.
      Snapshot MOT LAN dau attempt, giu nguyen qua moi Forward (TST07).
  [ ] candidate_costs(job, model, p_tilde): {(k, n): (dF_hat, dL_hat, C)} CHI cho node eligible (GPU+CPU+RAM).
      Tinh "after" tren ban sao utilization, KHONG mutate model. dL_hat dung frag.l_scale (placeholder 1.0 o unit test).
  [ ] cluster_best_cost(cands, k) -> (C*_k, valid): rong => (C_STAR_SENTINEL = 0.0, False) (F13/TST08).
  [ ] cluster_stats(model, job, p_tilde, cands) -> [K][10] = h0..h4/M, u, F_norm, n_eligible/M, C*, v_eligible.
  [ ] blocking(model, job) -> (n_g, n_blocked, ratio) qua formulas.cpu_ram_blocked (QD3: chi ghi log, khong vao mask).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..contracts.config import EnvironmentConfig, FragmentationConfig
from ..contracts.env_schema import Job
from .models import ResourceModel

Costs = Dict[Tuple[int, int], Tuple[float, float, float]]


class CostFeatureCalculator:
    def __init__(self, env: EnvironmentConfig, frag: FragmentationConfig):
        self.env, self.frag = env, frag
        self.p: Tuple[float, ...] = tuple(frag.p_init)

    def on_arrival(self, gpu_req: int) -> None:
        raise NotImplementedError("TODO(C2) T2.1")

    def snapshot_p_tilde(self, queue_gpu_reqs: Sequence[int]) -> Tuple[float, ...]:
        raise NotImplementedError("TODO(C2) T2.1")

    def candidate_costs(self, job: Job, model: ResourceModel, p_tilde: Sequence[float]) -> Costs:
        raise NotImplementedError("TODO(C2) T2.1")

    def cluster_best_cost(self, cands: Costs, k: int) -> Tuple[float, bool]:
        raise NotImplementedError("TODO(C2) T2.1")

    def cluster_stats(self, model: ResourceModel, job: Job, p_tilde: Sequence[float],
                      cands: Costs) -> List[List[float]]:
        raise NotImplementedError("TODO(C2) T2.1")

    def blocking(self, model: ResourceModel, job: Job) -> Tuple[int, int, Optional[float]]:
        raise NotImplementedError("TODO(C2) T2.1")
