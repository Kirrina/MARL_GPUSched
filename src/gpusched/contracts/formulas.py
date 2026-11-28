"""Cong thuc dung chung (spec muc V). CA HAI luong import tu day, KHONG ai tu viet lai.

Nguyen tac (Quyet dinh 1): Fragmentation/Load/Cost chi co MOT cai dat duy nhat o day.
  - Phia Environment (sim/cost.py) goi de tinh C_{i,n}, C_i*, mask... trong simulator.
  - Phia Learning (eval/metrics.py) goi de tinh F_eval, B4 voi p_eval.
Ham thuan tuy (pure): khong doc trang thai simulator, khong phu thuoc numpy.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple


# ---------- Fragmentation (MCG-Sched dieu chinh), spec 5.3-5.4 ----------
def fragmentation(r: int, p_tilde: Sequence[float], demands: Sequence[int]) -> float:
    """F(r) = r * P(D > r). r = GPU trong tren mot node."""
    if r < 0:
        raise ValueError("r < 0")
    return r * sum(p for p, d in zip(p_tilde, demands) if d > r)


def fragmentation_max(p_tilde: Sequence[float], demands: Sequence[int], gpu_per_node: int) -> float:
    return max(fragmentation(r, p_tilde, demands) for r in range(gpu_per_node + 1))


def delta_f(free: int, gpu_req: int, p_tilde: Sequence[float], demands: Sequence[int]) -> float:
    """Delta F = F(r - G_J) - F(r). < 0: giam phan manh."""
    if gpu_req > free:
        raise ValueError("node khong du GPU")
    return fragmentation(free - gpu_req, p_tilde, demands) - fragmentation(free, p_tilde, demands)


def delta_f_hat(free: int, gpu_req: int, p_tilde: Sequence[float], demands: Sequence[int],
                gpu_per_node: int, eps_f: float) -> float:
    fmax = fragmentation_max(p_tilde, demands, gpu_per_node)
    return delta_f(free, gpu_req, p_tilde, demands) / max(fmax, eps_f)


def cluster_fragmentation(free_per_node: Iterable[int], p_tilde: Sequence[float],
                          demands: Sequence[int]) -> float:
    return sum(fragmentation(r, p_tilde, demands) for r in free_per_node)


def cluster_fragmentation_norm(free_per_node: Sequence[int], p_tilde: Sequence[float],
                               demands: Sequence[int], gpu_per_node: int, eps_f: float) -> float:
    """F_i trong cluster_stats: sum_n F(r_n) / (M * F_max)."""
    fmax = fragmentation_max(p_tilde, demands, gpu_per_node)
    return cluster_fragmentation(free_per_node, p_tilde, demands) / (len(free_per_node) * max(fmax, eps_f))


def gpu_histogram(free_per_node: Iterable[int], gpu_per_node: int) -> List[int]:
    """h_d = so node con dung d GPU trong, d = 0..gpu_per_node."""
    h = [0] * (gpu_per_node + 1)
    for r in free_per_node:
        h[r] += 1
    return h


# ---------- Load balancing, spec 5.5 ----------
def load_imbalance(utils: Sequence[float]) -> float:
    k = len(utils)
    mean = sum(utils) / k
    return sum((u - mean) ** 2 for u in utils) / k


def delta_l(utils: Sequence[float], cluster_idx: int, gpu_req: int, cluster_total_gpus: int) -> float:
    after = list(utils)
    after[cluster_idx] += gpu_req / cluster_total_gpus
    return load_imbalance(after) - load_imbalance(utils)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def delta_l_hat(dl: float, l_scale: float, eps_l: float) -> float:
    return _clip(dl / max(l_scale, eps_l), -1.0, 1.0)


def placement_cost(df_hat: float, dl_hat: float, w: float) -> float:
    """C_{i,n} = (1-w)*dF_hat + w*dL_hat. A tinh, B chi doc qua PlacementResult."""
    return (1.0 - w) * df_hat + w * dl_hat


# ---------- Phan bo nhu cau GPU (EMA + queue), spec 5.1-5.2 ----------
def ema_update(p: Sequence[float], new_demand: int, demands: Sequence[int], alpha: float) -> Tuple[float, ...]:
    return tuple((1 - alpha) * pd + alpha * (1.0 if d == new_demand else 0.0) for pd, d in zip(p, demands))


def queue_distribution(queue_gpu_reqs: Sequence[int], demands: Sequence[int]) -> Optional[Tuple[float, ...]]:
    """p^Q. Queue rong -> None (khi do p_tilde = p)."""
    if not queue_gpu_reqs:
        return None
    n = len(queue_gpu_reqs)
    return tuple(sum(1 for g in queue_gpu_reqs if g == d) / n for d in demands)


def mix_distribution(p: Sequence[float], pq: Optional[Sequence[float]], lambda_q: float) -> Tuple[float, ...]:
    if pq is None:
        return tuple(p)
    return tuple((a + lambda_q * b) / (1.0 + lambda_q) for a, b in zip(p, pq))


# ---------- Metric danh gia doc lap (EV04, B4) ----------
def b4(free_per_node: Sequence[int], gpu_per_node: int, eps: float) -> float:
    """B4 = sum r_n * 1(0 < r_n < G) / (sum r_n + eps). Khong dung EMA/reward weights."""
    num = sum(r for r in free_per_node if 0 < r < gpu_per_node)
    return num / (sum(free_per_node) + eps)


# ---------- Quyet dinh 3: CPU/RAM blocking diagnostic (KHONG vao reward) ----------
def cpu_ram_blocked(nodes_free: Iterable[Tuple[int, int, int]], gpu_req: int, cpu_req: int,
                    ram_req: int) -> Tuple[int, int, Optional[float]]:
    """Tra ve (N_G, N_blocked, ratio). ratio = None neu N_G == 0 (ghi N/A).

    nodes_free: (gpu_free, cpu_free, ram_free) cua MOI node trong TOAN he thong.
    N_G       = #{n : gpu_free >= G_J}
    N_blocked = #{n : gpu_free >= G_J and (cpu_free < C_J or ram_free < M_J)}
    Khong anh huong Eligibility, mask, Gate hay reward.
    """
    n_g = n_blocked = 0
    for g, c, m in nodes_free:
        if g >= gpu_req:
            n_g += 1
            if c < cpu_req or m < ram_req:
                n_blocked += 1
    return n_g, n_blocked, (None if n_g == 0 else n_blocked / n_g)


# ---------- Percentile dung chung (A6: Q95|dL| cho L_scale; B4: p95 waiting) ----------
def percentile_nearest_rank(values: Iterable[float], q: float) -> float:
    """Nearest-rank: phan tu thu ceil(q*n) (dem tu 1) cua day da sap xep tang dan, q trong (0, 1].

    TRANG THAI: DRAFT cho den khi ca hai ky o IC0 (cam nang Phu luc D). Ca A6 va B4 PHAI goi ham nay
    de khong co hai quy uoc percentile khac nhau. Vi du: [1,2,3,4] -> q=0.95 tra 4, q=0.5 tra 2.
    """
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("percentile cua day rong")
    if not (0.0 < q <= 1.0):
        raise ValueError("q phai trong (0, 1]")
    rank = max(1, math.ceil(q * len(xs) - 1e-12))
    return xs[rank - 1]
