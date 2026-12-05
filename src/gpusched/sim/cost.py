"""Cum 2 - T2.1 | CostFeatureCalculator | Spec F01-F14 | Test TST07, TST08, QD3

Cong thuc dung chung nam trong contracts/formulas.py.
  - EMA bat dau tu p_init va cap nhat qua on_arrival() khi job moi den.
  - Dau moi attempt, caller truyen nhu cau GPU cua cac job khac dang cho vao
    snapshot_p_tilde(). Queue rong thi p_tilde bang p. Moi Forward dung lai snapshot do.
  - candidate_costs() tra (dF_hat, dL_hat, C) cho tung node du GPU, CPU va RAM.
    delta_l() tinh utilization sau cap phat tren ban sao.
  - cluster_best_cost() tra (C_STAR_SENTINEL, False) khi cluster thieu ung vien.
  - cluster_stats() ghep histogram, utilization, F_norm, ty le node eligible, C* va v_eligible.
  - blocking() tinh so lieu chan boi CPU/RAM de caller ghi log theo QD3.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..contracts.config import EnvironmentConfig, FragmentationConfig
from ..contracts.env_schema import Job
from ..contracts import formulas
from ..contracts.decision import C_STAR_SENTINEL
from .models import ResourceModel

Costs = Dict[Tuple[int, int], Tuple[float, float, float]]


class CostFeatureCalculator:
    def __init__(self, env: EnvironmentConfig, frag: FragmentationConfig):
        self.env, self.frag = env, frag
        self.p: Tuple[float, ...] = tuple(frag.p_init)

    def on_arrival(self, gpu_req: int) -> None:
        self.p = formulas.ema_update(
            self.p,
            gpu_req,
            self.frag.gpu_demands,
            self.frag.alpha_ema,
        )

    def snapshot_p_tilde(self, queue_gpu_reqs: Sequence[int]) -> Tuple[float, ...]:
        p_queue = formulas.queue_distribution(queue_gpu_reqs, self.frag.gpu_demands)
        return formulas.mix_distribution(self.p, p_queue, self.frag.lambda_queue)

    def candidate_costs(self, job: Job, model: ResourceModel, p_tilde: Sequence[float]) -> Costs:
        costs: Costs = {}
        eligible = model.eligible_nodes(job)
        utilization = model.cluster_utilization()
        gpus_per_cluster = self.env.nodes_per_cluster * self.env.gpu_per_node

        for k, node_mask in enumerate(eligible):
            if not any(node_mask):
                continue

            dl = formulas.delta_l(utilization, k, job.gpu_req, gpus_per_cluster)
            dl_hat = formulas.delta_l_hat(dl, self.frag.l_scale, self.frag.epsilon_l)

            for n, can_fit in enumerate(node_mask):
                if not can_fit:
                    continue

                node = model.clusters[k].nodes[n]
                df_hat = formulas.delta_f_hat(
                    node.gpu_free,
                    job.gpu_req,
                    p_tilde,
                    self.frag.gpu_demands,
                    self.env.gpu_per_node,
                    self.frag.epsilon_f,
                )
                cost = formulas.placement_cost(df_hat, dl_hat, self.frag.w)
                costs[(k, n)] = (df_hat, dl_hat, cost)

        return costs

    def cluster_best_cost(self, cands: Costs, k: int) -> Tuple[float, bool]:
        cluster_costs = []
        for (cluster_idx, _), (_, _, cost) in cands.items():
            if cluster_idx == k:
                cluster_costs.append(cost)

        if not cluster_costs:
            return C_STAR_SENTINEL, False

        return min(cluster_costs), True

    # Thứ tự stats [h0/M, h1/M, h2/M, h3/M, h4/M, u, F_norm, n_eligible/M, C*, v_eligible]
    def cluster_stats(
        self,
        model: ResourceModel,
        job: Job,
        p_tilde: Sequence[float],
        cands: Costs,
    ) -> List[List[float]]:

        stats: List[List[float]] = []
        eligible = model.eligible_nodes(job)

        for k, cluster in enumerate(model.clusters):
            free_gpus = [node.gpu_free for node in cluster.nodes]
            node_count = len(free_gpus)

            histogram = formulas.gpu_histogram(free_gpus, self.env.gpu_per_node)
            histogram_ratios = [count / node_count for count in histogram]
            fragmentation = formulas.cluster_fragmentation_norm(
                free_gpus,
                p_tilde,
                self.frag.gpu_demands,
                self.env.gpu_per_node,
                self.frag.epsilon_f,
            )
            eligible_ratio = sum(eligible[k]) / node_count
            best_cost, has_eligible_node = self.cluster_best_cost(cands, k)

            stats.append([
                *histogram_ratios,
                cluster.utilization,
                fragmentation,
                eligible_ratio,
                best_cost,
                float(has_eligible_node),
            ])

        return stats
    def blocking(self, model: ResourceModel, job: Job) -> Tuple[int, int, Optional[float]]:
        return formulas.cpu_ram_blocked(
            model.nodes_free(),
            job.gpu_req,
            job.cpu_req,
            job.ram_req,
        )
