"""Cum 1 - T1.1 | Mo hinh tai nguyen | Cam nang: phieu A1 | Spec: D01-D04 | Test: TST01, TST02
Schema Node/Cluster/Job o contracts/env_schema.py. File nay giu LOGIC doi tai nguyen; simulator la noi
DUY NHAT duoc sua tai nguyen.

TODO(C1):
  [ ] build: K cluster x M node tu EnvironmentConfig, moi node trong.
  [ ] allocate(job, k, n): kiem tra (job chua chay o dau, node can_fit) TRUOC khi tru GPU/CPU/RAM; loi => ValueError,
      KHONG thay doi gi (nguyen tu). Ghi so huu job_id -> (k, n, demand). running_jobs += 1.
  [ ] release(job_id): cong lai DUNG MOT LAN; release 2 lan / job khong ton tai => ValueError.
  [ ] check_invariants(): 0 <= free <= capacity; free + sum(demand dang chay) == capacity cho tung tai nguyen.
  [ ] eligible_nodes(job) -> [K][M] bool (du CA GPU+CPU+RAM tren cung node, D03).
  [ ] can_ever_fit(job): vua mot node TRONG HOAN TOAN? (Q06 UNSCHEDULABLE). Voi D3 moi job deu vua => TST11 phai tiem job.
  [ ] nodes_free() -> list (gpu, cpu, ram) moi node theo (cluster, node) tang dan (cho formulas.cpu_ram_blocked).
  [ ] Phai deepcopy duoc (clone o Cum 3): chi dung list/dict thuan, khong giu tham chieu ra ngoai.
Vi du (cam nang A.1): node (4,16,64); J1 (2,4,8) -> (2,12,56); J2 (4,1,4) that bai, state VAN (2,12,56); release J1 -> (4,16,64).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..contracts.config import EnvironmentConfig
from ..contracts.env_schema import Cluster, Job


class ResourceModel:
    def __init__(self, env: EnvironmentConfig):
        self.env = env
        self.clusters: List[Cluster] = []
        self.owner: Dict[int, Tuple[int, int, int, int, int]] = {}   # job_id -> (k, n, gpu, cpu, ram)
        raise NotImplementedError("TODO(C1) T1.1 build_clusters")

    def allocate(self, job: Job, k: int, n: int) -> None:
        raise NotImplementedError("TODO(C1) T1.1")

    def release(self, job_id: int) -> Tuple[int, int]:
        """Tra ve (k, n) cua node vua giai phong."""
        raise NotImplementedError("TODO(C1) T1.1")

    def location(self, job_id: int) -> Tuple[int, int]:
        raise NotImplementedError("TODO(C1) T1.1")

    def check_invariants(self) -> None:
        raise NotImplementedError("TODO(C1) T1.1")

    def eligible_nodes(self, job: Job) -> List[List[bool]]:
        raise NotImplementedError("TODO(C1) T1.1")

    def can_ever_fit(self, job: Job) -> bool:
        raise NotImplementedError("TODO(C1) T1.1")

    def nodes_free(self) -> List[Tuple[int, int, int]]:
        raise NotImplementedError("TODO(C1) T1.1")

    def cluster_utilization(self) -> List[float]:
        """u_i = 1 - gpu_free_i / gpu_total_i (dung cho L, Delta L)."""
        raise NotImplementedError("TODO(C1) T1.1")
