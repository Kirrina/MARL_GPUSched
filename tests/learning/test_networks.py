from dataclasses import replace

import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import SchedulingAction
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.fake_environment import FakeEnvironment
from gpusched.learning.masking import masked_distribution, select_action_index
from gpusched.learning.networks import build_networks

torch = pytest.importorskip("torch")


# TST15: Chọn một cluster hết chỗ trên FakeEnvironment rồi Forward.
# Bốn mạng trả đúng shape, dùng encoder riêng và chạy được backward.
def test_tst15_four_unshared_encoders_shared_cluster_weights():
    cfg = ExperimentConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = build_networks(
        cfg.env, replace(cfg.training, device=device), cfg.seeds.network_seed,
    )
    assert len(models) == 4

    encoder_params = [
        p for model in models.values() for p in model.node_encoder.parameters()
    ]
    assert len({id(p) for p in encoder_params}) == len(encoder_params)

    def as_tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    def features(decision):
        return (
            as_tensor(decision.node_features),
            as_tensor(decision.cluster_stats),
            as_tensor(decision.job_features),
            as_tensor(decision.p_tilde),
        )

    env = FakeEnvironment(cfg, seed=7)
    env.reset([JobRecord(0, 0.0, 2, 4, 16, 3.0)])
    management = env.run_until_next_decision()

    nodes, stats, job, p_tilde = features(management)
    mgmt_logits = models["management_actor"](nodes, stats, job)
    mgmt_value = models["management_critic"](nodes, stats, job, p_tilde)
    assert mgmt_logits.shape == (cfg.env.num_clusters,)
    assert mgmt_value.ndim == 0

    blocked = next(k for k, row in enumerate(management.eligible_nodes) if not any(row))
    env.apply_action(SchedulingAction.select_cluster(blocked))
    before = env.run_until_next_decision()
    assert before.current_cluster == blocked
    assert not any(before.alloc_mask)

    destination = before.forward_mask.index(True)
    env.apply_action(SchedulingAction.forward(destination))
    after = env.run_until_next_decision()
    assert after.current_cluster == destination

    outputs = [mgmt_logits, mgmt_value]
    cluster_actor = models["cluster_actor"]
    cluster_critic = models["cluster_critic"]

    for decision in (before, after):
        context = dict(
            current_cluster=decision.current_cluster,
            q_j=decision.q_j,
            visited_flags=as_tensor(decision.visited_flags),
        )
        base = features(decision)
        logits = cluster_actor(
            *base, alloc_delta_f=as_tensor(decision.alloc_delta_f), **context,
        )
        value = cluster_critic(*base, **context)
        assert logits.shape == (cfg.env.nodes_per_cluster + cfg.env.num_clusters,)
        assert value.ndim == 0

        mask = decision.alloc_mask + decision.forward_mask
        dist = masked_distribution(logits, mask)
        assert mask[select_action_index(dist, deterministic=True).item()]
        outputs.extend((logits, value))

    sum(output.square().sum() for output in outputs).backward()
    for parameter in models.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all().item()


# TST15: Điểm cao nhất thuộc hành động bị mask.
# Argmax và lấy mẫu chỉ chọn hành động hợp lệ, entropy khớp phân bố hai lựa chọn.
def test_tst15_never_sample_invalid():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logits = torch.tensor([2.0, 5.0, 1.0], device=device, requires_grad=True)
    dist = masked_distribution(logits, [True, False, True])

    assert dist.probs[1].item() == 0.0
    assert select_action_index(dist, deterministic=True).item() == 0

    generator = torch.Generator(device=device).manual_seed(
        ExperimentConfig().seeds.policy_seed,
    )
    sampled = {
        select_action_index(dist, deterministic=False, generator=generator).item()
        for _ in range(128)
    }
    assert sampled == {0, 2}

    expected = torch.distributions.Categorical(logits=logits[[0, 2]]).entropy()
    torch.testing.assert_close(dist.entropy(), expected)

    dist.entropy().backward()
    assert torch.isfinite(logits.grad).all().item()
    assert logits.grad[1].item() == 0.0

    with pytest.raises(ValueError, match="At least one action"):
        masked_distribution(logits, [False, False, False])