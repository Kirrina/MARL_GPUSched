"""Cum 2 - T2.4 | Management va Shared Cluster Actor/Critic | Spec NN01-NN09, A06-A09

build_networks() import torch, khoi tao bon mang theo network seed va tra nn.ModuleDict.
  - Moi mang co NodeEncoder rieng. Dai dien cluster ghep MEAN, MAX va cluster_stats.
  - Management Actor tra K logits. Management Critic tra gia tri V_M.
  - Cac cluster dung chung mot Cluster Actor va mot Cluster Critic.
    Actor tra M logits Allocate roi K logits Forward. Diem Allocate dung alloc_delta_f.
    Critic gom thong tin toan he thong, cluster hien tai, q_j, visited va p_tilde de tinh V_C.

TST15 kiem tra shape, encoder rieng va backward tren FakeEnvironment.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..contracts.config import EnvironmentConfig, TrainingConfig, FragmentationConfig
from ..contracts.decision import JOB_FEATURE_DIM, NODE_FEATURE_DIM,cluster_stats_dim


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

    from torch import nn, torch

    class NodeEncoder(nn.Module):
        def __init__(self, dims: NetworkDimensions):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(dims.node_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, dims.node_embed_dim),
            )

        def forward(self, node_features):
            return self.layers(node_features)

    def summarize_clusters(node_embeddings, cluster_stats):
        mean_embeddings = node_embeddings.mean(dim = -2)
        max_embeddings = node_embeddings.amax(dim = -2)

        return torch.cat(
            (mean_embeddings, max_embeddings, cluster_stats),
            dim = -1,
        )

    class ManagementActor(nn.Module):
        def __init__(self, dims: NetworkDimensions):
            super().__init__()
            self.node_encoder = NodeEncoder(dims)

            cluster_dim = 2 * dims.node_embed_dim + dims.cluster_stats_dim
            score_input_dim = cluster_dim + (2 * cluster_dim + dims.job_dim)
            self.score = nn.Sequential(
                nn.Linear(score_input_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, 1),
            )

        def forward(self, node_features, cluster_stats, job_features):
            embeddings = self.node_encoder(node_features)
            clusters = summarize_clusters(embeddings, cluster_stats)

            context = torch.cat(
                (clusters.mean(dim = -2), clusters.amax(dim = -2), job_features),
                dim = -1,
            )

            context_rows = context.unsqueeze(-2).expand(
                *clusters.shape[:-1], context.shape[-1],
            )

            candidates = torch.cat((clusters, context_rows), dim = -1)
            return self.score(candidates).squeeze(-1)

    class ManagementCritic(nn.Module):
        def __init__(self, dims: NetworkDimensions):
            super().__init__()
            self.node_encoder = NodeEncoder(dims)

            cluster_dim = 2 * dims.node_embed_dim + dims.cluster_stats_dim
            value_input_dim = 2 * cluster_dim + dims.job_dim + dims.p_dim

            self.value = nn.Sequential(
                nn.Linear(value_input_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, 1),
            )

        def forward(self, node_features, cluster_stats, job_features, p_tilde):
            embeddings = self.node_encoder(node_features)
            clusters = summarize_clusters(embeddings, cluster_stats)

            state_features = torch.cat(
                (
                    clusters.mean(dim=-2),
                    clusters.amax(dim=-2),
                    job_features,
                    p_tilde,
                ),
                dim=-1,
            )
            return self.value(state_features).squeeze(-1)

    class SharedClusterActor(nn.Module):
        def __init__(self, dims: NetworkDimensions):
            super().__init__()
            self.node_encoder = NodeEncoder(dims)

            cluster_dim = 2 * dims.node_embed_dim + dims.cluster_stats_dim
            context_dim = 3 * cluster_dim + dims.job_dim + 1 + dims.p_dim

            alloc_input_dim = dims.node_embed_dim + context_dim + 1
            forward_input_dim = cluster_dim + context_dim + 1

            self.allocate_score = nn.Sequential(
                nn.Linear(alloc_input_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, 1),
            )
            self.forward_score = nn.Sequential(
                nn.Linear(forward_input_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, 1),
            )

        def forward(
            self, node_features, cluster_stats, job_features, p_tilde,
            *, current_cluster: int, q_j: float, visited_flags, alloc_delta_f,
        ):
            embeddings = self.node_encoder(node_features)
            clusters = summarize_clusters(embeddings, cluster_stats)
            local_nodes = embeddings[current_cluster]

            context = torch.cat(
                (
                    clusters[current_cluster],
                    clusters.mean(dim = 0),
                    clusters.amax(dim = 0),
                    job_features,
                    job_features.new_tensor([q_j]),
                    p_tilde,
                ),
                dim = -1,
            )

            context_row = context.unsqueeze(0)

            alloc_input = torch.cat(
                (
                    local_nodes,
                    context_row.expand(local_nodes.shape[0], -1),
                    alloc_delta_f.unsqueeze(-1),
                ),
                dim = -1,
            )

            alloc_logits = self.allocate_score(alloc_input).squeeze(-1)

            forward_input = torch.cat(
                (
                    clusters,
                    context_row.expand(clusters.shape[0], -1),
                    visited_flags.unsqueeze(-1),
                ),
                dim = -1,
            )

            forward_logits = self.forward_score(forward_input).squeeze(-1)

            return torch.cat((alloc_logits, forward_logits), dim = -1)



    class SharedClusterCritic(nn.Module):
        def __init__(self, dims: NetworkDimensions):
            super().__init__()
            self.node_encoder = NodeEncoder(dims)

            cluster_dim = 2 * dims.node_embed_dim + dims.cluster_stats_dim
            value_input_dim = 4 * cluster_dim + dims.job_dim + 1 + dims.p_dim

            self.value = nn.Sequential(
                nn.Linear(value_input_dim, dims.hidden_dim),
                nn.ReLU(),
                nn.Linear(dims.hidden_dim, 1),
            )

        def forward(
            self, node_features, cluster_stats, job_features, p_tilde,
            *, current_cluster: int, q_j: float, visited_flags,
        ):
            embeddings = self.node_encoder(node_features)
            clusters = summarize_clusters(embeddings, cluster_stats)

            visited = visited_flags.unsqueeze(-1)
            visited_summary = (clusters * visited).sum(dim=0) / visited.sum()

            state_features = torch.cat(
                (
                    clusters[current_cluster],
                    clusters.mean(dim=0),
                    clusters.amax(dim=0),
                    visited_summary,
                    job_features,
                    job_features.new_tensor([q_j]),
                    p_tilde,
                ),
                dim=-1,
            )
            return self.value(state_features).squeeze(-1)

    dims = NetworkDimensions(
        num_clusters = env.num_clusters,
        nodes_per_cluster = env.nodes_per_cluster,
        job_dim = JOB_FEATURE_DIM,
        node_dim = NODE_FEATURE_DIM,
        cluster_stats_dim = cluster_stats_dim(env.gpu_per_node),
        p_dim = len(FragmentationConfig().gpu_demands),
        node_embed_dim = training.node_embed_dim,
        hidden_dim = training.hidden_dim,
    )

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        models = nn.ModuleDict({
            "management_actor": ManagementActor(dims),
            "management_critic": ManagementCritic(dims),
            "cluster_actor": SharedClusterActor(dims),
            "cluster_critic": SharedClusterCritic(dims),
        })

    encoder_params = [
        parameter
        for model in models.values()
        for parameter in model.node_encoder.parameters()
    ]
    if len({id(parameter) for parameter in encoder_params}) != len(encoder_params):
        raise ValueError("The four node encoders must have independent parameters")

    return models.to(training.device)
