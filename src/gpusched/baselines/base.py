"""Cum 4 - T4.1 (phan adapter, DA VIET) | Lop co so baseline | Cam nang: phieu A5.
Lop co so cho baseline. Cai dat day du phan GIAO DIEN hai buoc (I2); logic chon nam o lop con.

Simulator hoi MANAGEMENT truoc, roi CLUSTER. Baseline quyet dinh placement toan cuc MOT LAN o buoc
SELECT_CLUSTER, nho node do, roi tra ALLOCATE o buoc CLUSTER (khong Forward).
LUU Y (Rui ro 5): trang thai baseline (vd con tro round-robin) chi duoc cap nhat o SELECT_CLUSTER.
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

from ..contracts.decision import DecisionPoint, SchedulingAction
from ..contracts.enums import DecisionType

Placement = Tuple[int, int]   # (cluster, node)


class BaselineScheduler:
    name = "baseline"

    def __init__(self, gpu_per_node: int, cpu_per_node: int, ram_gib_per_node: int, seed: int = 0):
        self.gpu_per_node, self.cpu_per_node, self.ram_gib_per_node = gpu_per_node, cpu_per_node, ram_gib_per_node
        self.rng = random.Random(seed)
        self._pending: Optional[Placement] = None

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self._pending = None

    # --- giao dien Scheduler ---
    def select_action(self, d: DecisionPoint) -> SchedulingAction:
        if d.decision_type == DecisionType.MANAGEMENT:
            cluster, node = self.choose_placement(d)        # chi goi MOT LAN moi job
            self._pending = (cluster, node)
            return SchedulingAction.select_cluster(cluster)
        # Khong dung assert (bi tat khi chay python -O). Baseline V1 khong Forward.
        if self._pending is None or self._pending[0] != d.current_cluster:
            raise RuntimeError(f"{self.name}: buoc CLUSTER (cluster {d.current_cluster}) khong khop placement "
                               f"da chon o SELECT_CLUSTER ({self._pending})")
        node = self._pending[1]
        if d.alloc_mask is None or not (0 <= node < len(d.alloc_mask)) or not d.alloc_mask[node]:
            raise RuntimeError(f"{self.name}: node {node} da chon khong con hop le trong alloc_mask")
        self._pending = None                                 # mot placement chi dung cho dung mot ALLOCATE
        return SchedulingAction.allocate(node)

    # --- tien ich cho lop con ---
    def eligible_list(self, d: DecisionPoint) -> List[Placement]:
        """Danh sach (cluster,node) hop le theo thu tu tang dan (flatten, dung d.eligible_nodes)."""
        return [(k, n) for k, row in enumerate(d.eligible_nodes) for n, ok in enumerate(row) if ok]

    def free_raw(self, d: DecisionPoint, k: int, n: int) -> Tuple[int, int, int]:
        """(gpu_free, cpu_free, ram_free) tu node_features (chuan hoa theo dung luong node)."""
        g, c, m, _ = d.node_features[k][n]
        return (round(g * self.gpu_per_node), round(c * self.cpu_per_node), round(m * self.ram_gib_per_node))

    def job_raw(self, d: DecisionPoint) -> Tuple[int, int, int]:
        g, c, m = d.job_features
        return (round(g * self.gpu_per_node), round(c * self.cpu_per_node), round(m * self.ram_gib_per_node))

    # --- lop con phai cai dat ---
    def choose_placement(self, d: DecisionPoint) -> Placement:
        raise NotImplementedError
