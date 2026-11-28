"""Kiem tra hop dong. Dung trong contract test (CI cua ca hai luong) va co the bat khi debug."""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence

from .config import EnvironmentConfig, FragmentationConfig, WorkloadConfig
from .decision import (C_STAR_SENTINEL, JOB_FEATURE_DIM, NODE_FEATURE_DIM, DecisionPoint,
                       SchedulingAction, cluster_stats_dim)
from .enums import ActionType, DecisionType
from .workload_file import JobRecord


class ContractViolation(ValueError):
    pass


def _flat(x) -> Iterable[float]:
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif x is not None and not isinstance(x, bool):
        yield float(x)


def check_decision_point(dp: DecisionPoint, env: EnvironmentConfig, frag: FragmentationConfig) -> List[str]:
    errs: List[str] = []
    K, M = env.num_clusters, env.nodes_per_cluster
    if len(dp.job_features) != JOB_FEATURE_DIM:
        errs.append("job_features sai kich thuoc")
    if not (len(dp.node_features) == K and all(len(r) == M for r in dp.node_features)
            and all(len(v) == NODE_FEATURE_DIM for r in dp.node_features for v in r)):
        errs.append("node_features phai la [K][M][4]")
    sd = cluster_stats_dim(env.gpu_per_node)
    if not (len(dp.cluster_stats) == K and all(len(r) == sd for r in dp.cluster_stats)):
        errs.append(f"cluster_stats phai la [K][{sd}]")
    if len(dp.p_tilde) != len(frag.gpu_demands) or abs(sum(dp.p_tilde) - 1.0) > 1e-6:
        errs.append("p_tilde sai kich thuoc hoac tong != 1")
    if not (len(dp.eligible_nodes) == K and all(len(r) == M for r in dp.eligible_nodes)):
        errs.append("eligible_nodes phai la [K][M]")
    for name in ("job_features", "node_features", "cluster_stats", "p_tilde", "alloc_delta_f", "visited_flags"):
        for v in _flat(getattr(dp, name)):
            if not math.isfinite(v):
                errs.append(f"{name} co gia tri khong huu han")
                break
    if dp.q_j is not None and not (0.0 <= dp.q_j <= 1.0 and math.isfinite(dp.q_j)):
        errs.append("q_j ngoai [0,1]")
    shape_ok = not errs

    if dp.decision_type == DecisionType.MANAGEMENT:
        if dp.management_mask is None or len(dp.management_mask) != K or not all(dp.management_mask):
            errs.append("MASK01: management_mask phai la [K] va tat ca True")
        if not any(any(r) for r in dp.eligible_nodes):
            errs.append("Gate phai chan job khi khong co node hop le: khong duoc sinh DecisionPoint")
    else:
        for name in ("current_cluster", "q_j", "visited_flags", "alloc_mask", "alloc_delta_f", "forward_mask"):
            if getattr(dp, name) is None:
                errs.append(f"CLUSTER decision thieu {name}")
        if not errs:
            c = dp.current_cluster
            if len(dp.alloc_mask) != M or len(dp.alloc_delta_f) != M or len(dp.forward_mask) != K \
                    or len(dp.visited_flags) != K:  # type: ignore[arg-type]
                errs.append("alloc_mask/alloc_delta_f phai [M], forward_mask/visited_flags phai [K]")
            elif not (0 <= c < K):  # type: ignore[operator]
                errs.append("current_cluster ngoai khoang")
            else:
                if dp.forward_mask[c]:  # type: ignore[index]
                    errs.append("MASK03: khong duoc Forward ve chinh minh")
                if dp.visited_flags[c] != 1:  # type: ignore[index]
                    errs.append("visited_flags[current] phai = 1")
                if any(dp.forward_mask[k] and dp.visited_flags[k] == 1 for k in range(K)):  # type: ignore[index]
                    errs.append("MASK03: forward_mask cho phep cluster da tham")
                errs.extend(_check_cluster_masks(dp, K, M))
                for n in range(M):
                    if not dp.alloc_mask[n] and abs(dp.alloc_delta_f[n]) > 1e-12:  # type: ignore[index]
                        errs.append("alloc_delta_f phai = 0 tai node khong hop le")
                        break
                if not any(dp.alloc_mask) and not any(dp.forward_mask):  # type: ignore[arg-type]
                    errs.append("MASK06: khong con action hop le - phai xu ly truoc khi goi policy")
    if shape_ok:
        errs.extend(_check_cluster_eligibility_stats(dp, M))
    return errs


def _check_cluster_eligibility_stats(dp: DecisionPoint, M: int) -> List[str]:
    """cluster_stats[k] = [h0..hG, u, F_norm, n_eligible_frac, c_star, v_eligible] phai khop eligible_nodes[k].
    Cluster khong co node hop le: c_star = C_STAR_SENTINEL (0) va v_eligible = 0 (spec F13, TST08)."""
    errs: List[str] = []
    for k, row in enumerate(dp.eligible_nodes):
        n_el = sum(1 for ok in row if ok)
        n_frac, c_star, v_el = dp.cluster_stats[k][-3], dp.cluster_stats[k][-2], dp.cluster_stats[k][-1]
        if v_el != (1.0 if n_el > 0 else 0.0):
            errs.append(f"cluster {k}: v_eligible khong khop eligible_nodes")
        if abs(n_frac - n_el / M) > 1e-9:
            errs.append(f"cluster {k}: n_eligible_frac khong khop eligible_nodes")
        if n_el == 0 and c_star != C_STAR_SENTINEL:
            errs.append(f"cluster {k}: khong co node hop le thi c_star phai = C_STAR_SENTINEL ({C_STAR_SENTINEL})")
    return errs


def _check_cluster_masks(dp: DecisionPoint, K: int, M: int) -> List[str]:
    """MASK02/MASK03/MASK04 va tinh nhat quan visited_flags <-> q_j (chi goi khi kich thuoc da dung)."""
    errs: List[str] = []
    c = dp.current_cluster
    visited = dp.visited_flags or []
    if any(v not in (0.0, 1.0) for v in visited):
        errs.append("visited_flags chi nhan 0 hoac 1")
    forward_count = round((dp.q_j or 0.0) * (K - 1))
    if abs((dp.q_j or 0.0) * (K - 1) - forward_count) > 1e-9:
        errs.append("q_j phai bang forward_count/(K-1) voi forward_count nguyen")
    elif sum(1 for v in visited if v == 1.0) != forward_count + 1:
        errs.append("visited_flags phai danh dau dung forward_count+1 cluster (gom cluster hien tai)")
    if [bool(x) for x in dp.alloc_mask] != [bool(x) for x in dp.eligible_nodes[c]]:  # type: ignore[index,union-attr]
        errs.append("MASK02: alloc_mask phai trung eligible_nodes[current_cluster]")
    for k in range(K):
        if dp.forward_mask[k] and not any(dp.eligible_nodes[k]):  # type: ignore[index]
            errs.append("MASK03: forward_mask cho phep cluster dich khong co node hop le")
            break
    return errs


def check_action(dp: DecisionPoint, action: SchedulingAction) -> List[str]:
    t = action.action_type
    if dp.decision_type == DecisionType.MANAGEMENT:
        if t != ActionType.SELECT_CLUSTER:
            return ["MANAGEMENT chi nhan SELECT_CLUSTER"]
        ok = action.cluster is not None and 0 <= action.cluster < len(dp.management_mask or [])
        return [] if ok else ["cluster ngoai khoang"]
    if t == ActionType.FORWARD:
        ok = action.cluster is not None and 0 <= action.cluster < len(dp.forward_mask or []) \
            and bool(dp.forward_mask[action.cluster])  # type: ignore[index]
        return [] if ok else ["FORWARD sai mask"]
    if t == ActionType.ALLOCATE:
        ok = action.node_index is not None and 0 <= action.node_index < len(dp.alloc_mask or []) \
            and bool(dp.alloc_mask[action.node_index])  # type: ignore[index]
        return [] if ok else ["ALLOCATE sai mask"]
    return ["CLUSTER chi nhan FORWARD hoac ALLOCATE"]


def check_workload_jobs(jobs: Sequence[JobRecord], env: EnvironmentConfig, wl: WorkloadConfig) -> List[str]:
    errs: List[str] = []
    ids = set()
    last_t = -math.inf
    for j in jobs:
        if j.job_id in ids:
            errs.append(f"job_id trung: {j.job_id}")
        ids.add(j.job_id)
        if j.arrival_time < last_t:
            errs.append("jobs phai sap theo arrival_time")
        last_t = j.arrival_time
        if j.gpu_req not in wl.gpu_demands:
            errs.append(f"job {j.job_id}: gpu_req={j.gpu_req} ngoai {wl.gpu_demands}")
        if j.cpu_req <= 0 or j.cpu_req > env.cpu_per_node:
            errs.append(f"job {j.job_id}: cpu_req khong vua node")
        if j.ram_req <= 0 or j.ram_req > env.ram_gib_per_node:
            errs.append(f"job {j.job_id}: ram_req khong vua node")
        if not (j.duration > 0 and math.isfinite(j.duration)):
            errs.append(f"job {j.job_id}: duration phai > 0")
    return errs


def require(errors: List[str]) -> None:
    if errors:
        raise ContractViolation("; ".join(errors))
