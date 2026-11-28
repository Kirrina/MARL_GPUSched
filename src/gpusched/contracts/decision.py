"""C2 - DecisionPoint / SchedulingAction / PlacementResult / Terminal (I1, I2, I3).

Nguyen tac: A (simulator) CAP THUA, B tu chon dung gi. Khong co duration/remaining time (D07).
Moi so thuc huu han. Tensor sap theo cluster_id, node_id tang dan; p_tilde theo thu tu gpu_demands.
Dung list long nhau (khong numpy) de contracts/ khong co dependency; B tu doi sang tensor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .enums import ActionType, DecisionType, PlacementStatus
from .version import CONTRACT_VERSION

JOB_FEATURE_DIM = 3          # gpu_req/G, cpu_req/cpu_node, ram_req/ram_node
NODE_FEATURE_DIM = 4         # gpu_free/G, cpu_free/cpu_node, ram_free/ram_node, running_jobs/G
NODE_FEATURE_NAMES = ("gpu_free_frac", "cpu_free_frac", "ram_free_frac", "running_jobs_frac")


def cluster_stats_dim(gpu_per_node: int) -> int:
    """histogram (G+1) + [u, F_norm, n_eligible_frac, c_star, v_eligible] = 10 voi G=4."""
    return (gpu_per_node + 1) + 5


def cluster_stats_names(gpu_per_node: int) -> tuple:
    return tuple(f"h{d}" for d in range(gpu_per_node + 1)) + (
        "u", "F_norm", "n_eligible_frac", "c_star", "v_eligible")


# Sentinel cho c_star khi cluster khong co node hop le (spec F13, TST08): C*_i = 0 va v_eligible = 0.
# v_eligible = 0 moi la chi bao that su; KHONG duoc coi 0 la cost that (EV09). Khong dung inf/NaN.
C_STAR_SENTINEL = 0.0


@dataclass
class DecisionPoint:
    decision_type: DecisionType
    episode_id: int
    attempt_id: int
    job_id: int
    sim_time: float
    job_features: List[float]                     # [3]
    node_features: List[List[List[float]]]        # [K][M][4]
    cluster_stats: List[List[float]]              # [K][cluster_stats_dim]
    p_tilde: List[float]                          # [|D|] snapshot p~ cua attempt (truoc/sau allocation dung chung)
    eligible_nodes: List[List[bool]]              # [K][M] - TOAN he thong; baseline can dung (xem CHANGELOG 1.0.0)
    # --- MANAGEMENT ---
    management_mask: Optional[List[bool]] = None  # [K], tat ca True khi Gate cho qua (MASK01)
    # --- CLUSTER ---
    current_cluster: Optional[int] = None
    q_j: Optional[float] = None                   # forward_count / (K-1)
    visited_flags: Optional[List[float]] = None   # [K], cluster hien tai tinh la da tham
    alloc_mask: Optional[List[bool]] = None       # [M]
    alloc_delta_f: Optional[List[float]] = None   # [M] dF_hat, 0 tai node khong hop le
    forward_mask: Optional[List[bool]] = None     # [K]
    contract_version: str = CONTRACT_VERSION


@dataclass(frozen=True)
class SchedulingAction:
    action_type: ActionType
    cluster: Optional[int] = None       # SELECT_CLUSTER, FORWARD
    node_index: Optional[int] = None    # ALLOCATE (trong cluster hien tai)

    @classmethod
    def select_cluster(cls, cluster: int) -> "SchedulingAction":
        return cls(ActionType.SELECT_CLUSTER, cluster=cluster)

    @classmethod
    def forward(cls, cluster: int) -> "SchedulingAction":
        return cls(ActionType.FORWARD, cluster=cluster)

    @classmethod
    def allocate(cls, node_index: int) -> "SchedulingAction":
        return cls(ActionType.ALLOCATE, node_index=node_index)


@dataclass
class PlacementResult:
    """Quyet dinh 1: Simulator tra SU KIEN + COST, KHONG tra reward. Learning (B) tinh reward
    tu RewardConfig:  R_M = -C_final - lambda_M*1(i_final != i_init);  R_C^alloc = -C;
    R_C^fwd = -beta*(b^(n-1)-1) neu forced, -beta*b^(n-1) neu proactive (n = forward_index)."""
    status: PlacementStatus
    kind: ActionType
    error: Optional[str] = None
    job_id: Optional[int] = None                  # 1.1.0: de B ghep JobTrajectory khong can giu DecisionPoint
    attempt_id: Optional[int] = None              # 1.1.0: ghep theo attempt_id, khong chi theo job_id
    initial_cluster: Optional[int] = None         # co sau SELECT_CLUSTER
    forward_index: Optional[int] = None           # FORWARD: n, bat dau tu 1
    is_forced: Optional[bool] = None              # FORWARD: True neu cluster hien tai KHONG co node hop le
    placement_cost: Optional[float] = None        # ALLOCATE: C_{i,n}
    final_cluster: Optional[int] = None           # ALLOCATE
    final_node: Optional[int] = None              # ALLOCATE
    delta_f_hat: Optional[float] = None           # ALLOCATE: chi de chan doan
    delta_l_hat: Optional[float] = None           # ALLOCATE: chi de chan doan
    attempt_closed: bool = False                  # True khi ALLOCATE (hoac requeue an toan, dormant)
    requeued: bool = False                        # dormant V1 (RWD05)


@dataclass(frozen=True)
class Terminal:
    episode_id: int
    sim_time: float
    reason: str = "episode_complete"
