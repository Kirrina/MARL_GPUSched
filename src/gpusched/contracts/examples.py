"""Vi du hop le (cung la GOLDEN scenario 01: he thong trong, job 2 GPU / 4 CPU / 16 GiB).

Cong dung:
  - sim/observations.py (Cum 2): observation builder that PHAI cho ket qua trung voi ham o day.
  - learning/fake_environment.py (Cum 0) va learning/networks.py (Cum 2): DecisionPoint mau.
Gia tri ky vong tinh tay nam o tests/contracts/golden/s01_empty_system_job2gpu.json.
example_cluster_decision(forward_count=m): coi nhu da Forward m lan qua m cluster co id nho nhat khac current.
"""
from __future__ import annotations

from typing import List

from . import formulas as fm
from .config import EnvironmentConfig, FragmentationConfig
from .decision import DecisionPoint
from .enums import DecisionType


def _common(env: EnvironmentConfig, frag: FragmentationConfig, gpu: int, cpu: int, ram: int):
    K, M, G = env.num_clusters, env.nodes_per_cluster, env.gpu_per_node
    p, demands = tuple(frag.p_init), frag.gpu_demands       # queue rong -> p_tilde = p
    free = [[G] * M for _ in range(K)]
    utils = [0.0] * K
    df_hat = [[fm.delta_f_hat(free[k][n], gpu, p, demands, G, frag.epsilon_f) for n in range(M)]
              for k in range(K)]
    stats: List[List[float]] = []
    for k in range(K):
        dl = fm.delta_l(utils, k, gpu, env.cluster_gpus)
        dlh = fm.delta_l_hat(dl, frag.l_scale, frag.epsilon_l)
        costs = [fm.placement_cost(df_hat[k][n], dlh, frag.w) for n in range(M)]
        hist = fm.gpu_histogram(free[k], G)
        stats.append([h / M for h in hist]
                     + [utils[k], fm.cluster_fragmentation_norm(free[k], p, demands, G, frag.epsilon_f),
                        1.0, min(costs), 1.0])
    node_features = [[[1.0, 1.0, 1.0, 0.0] for _ in range(M)] for _ in range(K)]
    job_features = [gpu / G, cpu / env.cpu_per_node, ram / env.ram_gib_per_node]
    return K, M, p, df_hat, stats, node_features, job_features


def example_management_decision(env: EnvironmentConfig, frag: FragmentationConfig, gpu: int = 2,
                                cpu: int = 4, ram: int = 16, episode_id: int = 0,
                                attempt_id: int = 0, job_id: int = 0) -> DecisionPoint:
    K, M, p, _, stats, nf, jf = _common(env, frag, gpu, cpu, ram)
    return DecisionPoint(
        decision_type=DecisionType.MANAGEMENT, episode_id=episode_id, attempt_id=attempt_id,
        job_id=job_id, sim_time=0.0, job_features=jf, node_features=nf, cluster_stats=stats,
        p_tilde=list(p), eligible_nodes=[[True] * M for _ in range(K)], management_mask=[True] * K)


def example_cluster_decision(env: EnvironmentConfig, frag: FragmentationConfig, current_cluster: int = 0,
                             forward_count: int = 0, gpu: int = 2, cpu: int = 4, ram: int = 16,
                             episode_id: int = 0, attempt_id: int = 0, job_id: int = 0) -> DecisionPoint:
    K, M, p, df_hat, stats, nf, jf = _common(env, frag, gpu, cpu, ram)
    if not 0 <= forward_count <= env.forward_count_max:
        raise ValueError("forward_count phai trong [0, K-1]")
    # Da Forward forward_count lan => da tham forward_count cluster TRUOC (chon cluster nho nhat khac current)
    # + cluster hien tai. Forward chi toi cluster chua tham (MASK03).
    previous = [k for k in range(K) if k != current_cluster][:forward_count]
    visited = [1.0 if (k == current_cluster or k in previous) else 0.0 for k in range(K)]
    return DecisionPoint(
        decision_type=DecisionType.CLUSTER, episode_id=episode_id, attempt_id=attempt_id,
        job_id=job_id, sim_time=0.0, job_features=jf, node_features=nf, cluster_stats=stats,
        p_tilde=list(p), eligible_nodes=[[True] * M for _ in range(K)],
        current_cluster=current_cluster, q_j=forward_count / env.forward_count_max,
        visited_flags=visited, alloc_mask=[True] * M, alloc_delta_f=list(df_hat[current_cluster]),
        forward_mask=[visited[k] == 0.0 for k in range(K)])
