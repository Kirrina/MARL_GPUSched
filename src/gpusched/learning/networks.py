"""Cum 2 - T2.4 | 4 encoder, Management Actor/Critic, Shared Cluster Actor/Critic | Cam nang: phieu B2 | Spec: NN01-NN09, A06-A09
Test: TST15. Can `pip install -e ".[learning]"` (torch). KHONG import torch o dau module: import trong ham.

TODO(C2):
  [ ] 4 NodeEncoder DOC LAP: E_M^A, E_M^V, E_C^A, E_C^V (khong chia se tham so, kiem bang id tham so).
  [ ] Cluster summary g_i = [MEAN_n e || MAX_n e || cluster_stats[i]] (bat bien hoan vi, khong GNN).
  [ ] ManagementActor -> K logits (KHONG mask cluster thieu cho cuc bo); ManagementCritic -> V_M.
  [ ] SharedClusterActor -> [M alloc logits || K forward logits] (thu tu ky o IC0); node score co alloc_delta_f.
      MOT bo trong so dung cho moi cluster; SharedClusterCritic nhan q_j, visited, p_tilde (CTDE, khong duration).
  [ ] Chay tren FakeEnvironment (Cum 0) - chua can simulator that. Forward that tren DecisionPoint that o Cum 4 (IC1).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..contracts.config import EnvironmentConfig, TrainingConfig


@dataclass(frozen=True)
class NetworkDimensions:
    num_clusters: int
    nodes_per_cluster: int
    job_dim: int
    node_dim: int
    cluster_stats_dim: int
    p_dim: int
    node_embed_dim: int
    hidden_dim: int


def build_networks(env: EnvironmentConfig, training: TrainingConfig, seed: int):
    """Tra ve doi tuong chua 4 mang (torch.nn.Module) + kiem tra tham so khong chia se."""
    raise NotImplementedError("TODO(C2) T2.4")
