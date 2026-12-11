"""Cum 2 - T2.2 | ObservationBuilder -> DecisionPoint C2 | Spec MASK01-06

Moi lan build doc trang thai tai nguyen hien tai va dung snapshot p_tilde cua attempt.
  - Management gom dac trung job, node, cluster va eligibility. Mask cho phep chon moi cluster.
  - Cluster dung eligibility cua cluster hien tai de tao alloc_mask, kem dF_hat cho node hop le.
    Forward chi toi cluster khac, chua tham va co node hop le. q_j = forward_count / (K - 1).
  - Ca hai builder kiem tra DecisionPoint bang check_decision_point(). D07 gioi han quan sat
    o tai nguyen hien tai va du lieu job duoc phep dua vao C2.

TST04 kiem tra Management mask va ca bat buoc Forward. Golden s01 doi chieu trang thai trong.
"""
from __future__ import annotations

from typing import List, Sequence

from ..contracts.config import EnvironmentConfig, FragmentationConfig
from ..contracts.decision import DecisionPoint
from ..contracts.env_schema import Job
from ..contracts.enums import DecisionType
from ..contracts.validators import check_decision_point
from .cost import CostFeatureCalculator, Costs
from .models import ResourceModel


class ObservationBuilder:
    def __init__(self, env: EnvironmentConfig, frag: FragmentationConfig, cost: CostFeatureCalculator):
        self.env, self.frag, self.cost = env, frag, cost

    def build_management(self, model: ResourceModel, job: Job, p_tilde: Sequence[float], cands: Costs,
                         *, episode_id: int, attempt_id: int, sim_time: float) -> DecisionPoint:
        env = self.env

        job_features = [
            job.gpu_req / env.gpu_per_node,
            job.cpu_req / env.cpu_per_node,
            job.ram_req / env.ram_gib_per_node,
        ]

        node_features = [
            [
                [
                    node.gpu_free / env.gpu_per_node,
                    node.cpu_free / env.cpu_per_node,
                    node.ram_free / env.ram_gib_per_node,
                    node.running_jobs / env.gpu_per_node,
                ]
                for node in cluster.nodes
            ]
            for cluster in model.clusters
        ]

        decision = DecisionPoint(
            decision_type=DecisionType.MANAGEMENT,
            episode_id=episode_id,
            attempt_id=attempt_id,
            job_id=job.job_id,
            sim_time=sim_time,
            job_features=job_features,
            node_features=node_features,
            cluster_stats=self.cost.cluster_stats(model, job, p_tilde, cands),
            p_tilde=list(p_tilde),
            eligible_nodes=model.eligible_nodes(job),
            management_mask=[True]*env.num_clusters,
        )

        errors = check_decision_point(decision, env, self.frag)
        if errors:
            raise ValueError(", ".join(errors))

        return decision

    def build_cluster(self, model: ResourceModel, job: Job, p_tilde: Sequence[float], cands: Costs,
                      *, current: int, visited: List[bool], forward_count: int,
                      episode_id: int, attempt_id: int, sim_time: float) -> DecisionPoint:

        env = self.env

        if not 0 <= current < env.num_clusters:
            raise ValueError(f"Invalid cluster index: {current}")

        eligible_nodes = model.eligible_nodes(job)
        alloc_mask = eligible_nodes[current].copy()

        job_features = [
            job.gpu_req / env.gpu_per_node,
            job.cpu_req / env.cpu_per_node,
            job.ram_req / env.ram_gib_per_node,
        ]

        node_features = [
            [
                [
                    node.gpu_free / env.gpu_per_node,
                    node.cpu_free / env.cpu_per_node,
                    node.ram_free / env.ram_gib_per_node,
                    node.running_jobs / env.gpu_per_node,
                ]
                for node in cluster.nodes
            ]
            for cluster in model.clusters
        ]

        decision = DecisionPoint(
            decision_type=DecisionType.CLUSTER,
            episode_id=episode_id,
            attempt_id=attempt_id,
            job_id=job.job_id,
            sim_time=sim_time,
            job_features=job_features,
            node_features=node_features,
            cluster_stats=self.cost.cluster_stats(model, job, p_tilde, cands),
            p_tilde=list(p_tilde),
            eligible_nodes=eligible_nodes,
            management_mask=None,
            current_cluster=current,
            q_j = forward_count / env.forward_count_max,
            visited_flags=[float(seen) for seen in visited],
            alloc_mask = alloc_mask,
            alloc_delta_f=[
                cands[current, n][0] if can_fit else 0.0
                for n, can_fit in enumerate(alloc_mask)
            ],
            forward_mask=[
                k != current and not seen and any(node_mask)
                for k, (node_mask, seen) in enumerate(zip(eligible_nodes, visited))
            ]
        )

        errors = check_decision_point(decision, env, self.frag)
        if errors:
            raise ValueError(", ".join(errors))

        return decision
