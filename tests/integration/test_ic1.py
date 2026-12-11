"""IC1: mạng Cụm 2 chọn action theo mask trên DecisionPoint của simulator thật."""

import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import DecisionPoint, SchedulingAction, Terminal
from gpusched.contracts.enums import DecisionType, EventType
from gpusched.contracts.event_log import InMemoryEventLog
from gpusched.contracts.runner import run_episode
from gpusched.contracts.validators import check_decision_point
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.masking import masked_distribution, select_action_index
from gpusched.learning.networks import build_networks
from gpusched.sim.simulator import EventSimulator

torch = pytest.importorskip("torch")


class _ArgmaxNetworkScheduler:
    name = "ic1-network-argmax"

    def __init__(self, cfg, models):
        self.cfg = cfg
        self.models = models.eval()

    def reset(self, seed: int) -> None:
        """Argmax không có RNG hay trạng thái giữa các episode."""

    @torch.inference_mode()
    def select_action(self, decision: DecisionPoint) -> SchedulingAction:
        env = self.cfg.env
        errors = check_decision_point(decision, env, self.cfg.frag)
        assert not errors, errors

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=self.cfg.training.device)

        features = (tensor(decision.node_features), tensor(decision.cluster_stats), tensor(decision.job_features))
        p_tilde = tensor(decision.p_tilde)
        management = decision.decision_type == DecisionType.MANAGEMENT
        if management:
            logits = self.models["management_actor"](*features)
            value = self.models["management_critic"](*features, p_tilde)
            mask = decision.management_mask
            expected_size = env.num_clusters
        else:
            context = dict(
                current_cluster=decision.current_cluster,
                q_j=decision.q_j,
                visited_flags=tensor(decision.visited_flags),
            )
            logits = self.models["cluster_actor"](
                *features, p_tilde, alloc_delta_f=tensor(decision.alloc_delta_f), **context,
            )
            value = self.models["cluster_critic"](*features, p_tilde, **context)
            mask = decision.alloc_mask + decision.forward_mask
            expected_size = env.nodes_per_cluster + env.num_clusters

        assert logits.shape == (expected_size,)
        assert logits.isfinite().all().item()
        assert value.ndim == 0 and value.isfinite().item()

        distribution = masked_distribution(logits, mask)
        index = select_action_index(distribution, deterministic=True).item()
        assert mask[index]
        if management:
            return SchedulingAction.select_cluster(index)
        if index < env.nodes_per_cluster:
            return SchedulingAction.allocate(index)
        return SchedulingAction.forward(index - env.nodes_per_cluster)


def test_ic1_networks_forward_on_real_decisions():
    cfg = ExperimentConfig()
    models = build_networks(cfg.env, cfg.training, cfg.seeds.network_seed)
    with torch.no_grad():
        # Management chọn cluster 0 khi hòa. Cluster chấm Allocate cao hơn Forward
        # để argmax chỉ vượt qua được cluster đã đầy nếu áp đúng mask.
        for head, score in (
            (models["management_actor"].score, 0.0),
            (models["cluster_actor"].allocate_score, 1.0),
            (models["cluster_actor"].forward_score, 0.0),
        ):
            head[-1].weight.zero_()
            head[-1].bias.fill_(score)

    nodes = cfg.env.nodes_per_cluster
    jobs = [JobRecord(job_id, 0.0, cfg.env.gpu_per_node, 4, 16, 3.0) for job_id in range(nodes + 1)]
    log = InMemoryEventLog()
    sim = EventSimulator(cfg, log)
    sim.reset(jobs, episode_id=7)
    scheduler = _ArgmaxNetworkScheduler(cfg, models)

    actions = []
    expected = []
    for node in range(nodes):
        expected.extend((SchedulingAction.select_cluster(0), SchedulingAction.allocate(node)))
    expected.extend((SchedulingAction.select_cluster(0), SchedulingAction.forward(1), SchedulingAction.allocate(0)))

    terminal, steps = run_episode(
        sim, scheduler, on_step=lambda decision, action, result: actions.append(action), max_steps=len(expected),
    )

    assert actions == expected
    assert steps == len(expected)
    assert terminal == Terminal(episode_id=7, sim_time=3.0)
    forwarded, = [record for record in log.records if record.event_type == EventType.FORWARD]
    assert (forwarded.job_id, forwarded.cluster, forwarded.is_forced) == (jobs[-1].job_id, 1, True)
    assert [record.job_id for record in log.records if record.event_type == EventType.COMPLETE] == [
        job.job_id for job in jobs
    ]
