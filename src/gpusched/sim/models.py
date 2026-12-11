"""Cum 1 - T1.1 | Mo hinh tai nguyen | Cam nang: phieu A1 | Spec: D01-D04 | Test: TST01, TST02
Schema Node/Cluster/Job o contracts/env_schema.py. File nay giu LOGIC doi tai nguyen; simulator la noi
DUY NHAT duoc sua tai nguyen.

Da trien khai:
  - build: K cluster x M node tu EnvironmentConfig, moi node trong.
  - allocate(job, k, n): kiem tra (job chua chay o dau, node can_fit) TRUOC khi tru GPU/CPU/RAM; loi => ValueError,
      KHONG thay doi gi (nguyen tu). Ghi so huu job_id -> (k, n, demand). running_jobs += 1.
  - release(job_id): cong lai DUNG MOT LAN; release 2 lan / job khong ton tai => ValueError.
  - check_invariants(): 0 <= free <= capacity; free + sum(demand dang chay) == capacity cho tung tai nguyen.
  - eligible_nodes(job) -> [K][M] bool (du CA GPU+CPU+RAM tren cung node, D03).
  - can_ever_fit(job): vua mot node TRONG HOAN TOAN? (Q06 UNSCHEDULABLE). Voi D3 moi job deu vua => TST11 phai tiem job.
  - nodes_free() -> list (gpu, cpu, ram) moi node theo (cluster, node) tang dan (cho formulas.cpu_ram_blocked).
  - Trang thai dung list/dict thuan de ho tro deepcopy khi clone o Cum 3.
Vi du (cam nang A.1): node (4,16,64); J1 (2,4,8) -> (2,12,56); J2 (4,1,4) that bai, state VAN (2,12,56); release J1 -> (4,16,64).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..contracts.config import EnvironmentConfig
from ..contracts.env_schema import Cluster, Job, Node


class ResourceModel:
    def __init__(self, env: EnvironmentConfig):
        self.env = env
        self.clusters: List[Cluster] = []
        self.owner: Dict[int, Tuple[int, int, int, int, int]] = {}   # job_id -> (k, n, gpu, cpu, ram)

        for k in range(env.num_clusters):
            nodes: List[Node] = []

            for n in range(env.nodes_per_cluster):
                nodes.append(
                    Node(
                        cluster_id = k,
                        node_id = n,
                        gpu_capacity = env.gpu_per_node,
                        cpu_capacity = env.cpu_per_node,
                        ram_capacity = env.ram_gib_per_node,
                        gpu_free = env.gpu_per_node,
                        cpu_free = env.cpu_per_node,
                        ram_free = env.ram_gib_per_node,
                    )
                )
            self.clusters.append(Cluster(cluster_id = k, nodes = nodes))

    def allocate(self, job: Job, k: int, n: int) -> None:
        if not 0 <= k < len(self.clusters):
            raise ValueError(f"Invalid Cluster Index: {k}")
        
        nodes = self.clusters[k].nodes
        if not 0 <= n < len(nodes):
            raise ValueError(f"Invalid Node Index: {n}")
        
        if job.job_id in self.owner:
            raise ValueError(f"Job {job.job_id} is already allocated")
        
        gpu, cpu, ram = job.gpu_req, job.cpu_req, job.ram_req
        if min(gpu, cpu, ram) <= 0:
            raise ValueError("Job resources requests must be positive")

        node = nodes[n]
        if not node.can_fit(job):
            raise ValueError(f"Node ({k},{n}) cannot fit job {job.job_id}")

        node.gpu_free -= gpu
        node.cpu_free -= cpu
        node.ram_free -= ram
        node.running_jobs += 1
        self.owner[job.job_id] = (k, n, gpu, cpu, ram)

         

    def release(self, job_id: int) -> Tuple[int, int]:
        if job_id not in self.owner:
            raise ValueError(f"Job {job_id} is not allocated")
        
        k, n, gpu, cpu, ram = self.owner[job_id]
        node = self.clusters[k].nodes[n]

        node.cpu_free += cpu
        node.gpu_free += gpu
        node.ram_free += ram
        node.running_jobs -= 1

        del self.owner[job_id]
        return k, n

    def location(self, job_id: int) -> Tuple[int, int]:
        if job_id not in self.owner:
            raise ValueError(f"Job {job_id} is not allocated")

        k, n, *_ = self.owner[job_id]
        return k, n

    def check_invariants(self) -> None:
        allocated = {}
        for k,n,gpu,cpu,ram in self.owner.values():
            if not 0 <= k < len(self.clusters) or not 0 <= n < len(self.clusters[k].nodes):
                raise ValueError(f"Owner points to an Invalid node ({k},{n})")

            totals = allocated.setdefault((k,n), [0,0,0,0])
            totals[0] += gpu
            totals[1] += cpu
            totals[2] += ram
            totals[3] += 1

        for k, cluster in enumerate(self.clusters):
            for n, node in enumerate(cluster.nodes):
                gpu, cpu, ram, jobs = allocated.get((k,n), (0,0,0,0))
                resources = (
                    ("GPU", node.gpu_free, gpu, node.gpu_capacity),
                    ("CPU", node.cpu_free, cpu, node.cpu_capacity),
                    ("RAM", node.ram_free, ram, node.ram_capacity),
                )

                for name, free, used, capacity in resources:
                    if not 0 <= free <= capacity or free + used != capacity:
                        raise ValueError(
                            f"Node ({k}, {n}) {name}: free={free}, "
                            f"allocated={used}, capacity={capacity}"
                        )

                if node.running_jobs != jobs:
                    raise AssertionError(f"Node ({k}, {n}) has an incorrect running_jobs count")

    def eligible_nodes(self, job: Job) -> List[List[bool]]:
        return [
            [node.can_fit(job) for node in cluster.nodes]
            for cluster in self.clusters
        ]

    def can_ever_fit(self, job: Job) -> bool:
        return any(
            job.gpu_req <= node.gpu_capacity
            and job.cpu_req <= node.cpu_capacity
            and job.ram_req <= node.ram_capacity
            for cluster in self.clusters
            for node in cluster.nodes
        )

    def nodes_free(self) -> List[Tuple[int, int, int]]:
        return [
            (node.gpu_free, node.cpu_free, node.ram_free)
            for cluster in self.clusters
            for node in cluster.nodes
        ]

    def cluster_utilization(self) -> List[float]:
        """u_i = 1 - gpu_free_i / gpu_total_i (dung cho L, Delta L)."""
        return [ cluster.utilization for cluster in self.clusters]
