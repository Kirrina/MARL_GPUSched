"""TST20: checkpoint roundtrip voi bon mang, optimizer va hanh dong argmax."""
from copy import deepcopy
from dataclasses import replace
import random

import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import SchedulingAction
from gpusched.contracts.version import CONTRACT_VERSION
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.checkpoint import (
    load_checkpoint,
    save_best_checkpoint,
    save_checkpoint,
)
from gpusched.learning.fake_environment import FakeEnvironment
from gpusched.learning.masking import masked_distribution, select_action_index
from gpusched.learning.networks import build_networks

torch = pytest.importorskip("torch")


def _assert_nested_equal(actual, expected):
    if torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def test_tst20_checkpoint_roundtrip_argmax(tmp_path):
    cfg = ExperimentConfig()
    training_cfg = replace(
        cfg.training,
        device="cpu",
        node_embed_dim=8,
        hidden_dim=16,
    )
    models = build_networks(cfg.env, training_cfg, cfg.seeds.network_seed)

    def make_optimizers(networks):
        return {
            name: torch.optim.Adam(
                model.parameters(),
                lr=(
                    training_cfg.actor_lr
                    if name.endswith("actor")
                    else training_cfg.critic_lr
                ),
            )
            for name, model in networks.items()
        }

    optimizers = make_optimizers(models)
    for optimizer in optimizers.values():
        optimizer.zero_grad()
    loss = sum(
        parameter.square().sum()
        for model in models.values()
        for parameter in model.parameters()
    )
    loss.backward()
    for optimizer in optimizers.values():
        optimizer.step()

    def argmax_actions(networks):
        env = FakeEnvironment(cfg, seed=41)
        env.reset([JobRecord(0, 0.0, 2, 4, 16, 3.0)])
        management = env.run_until_next_decision()

        def as_tensor(values):
            return torch.as_tensor(values, dtype=torch.float32)

        management_logits = networks["management_actor"](
            as_tensor(management.node_features),
            as_tensor(management.cluster_stats),
            as_tensor(management.job_features),
        )
        assert management.management_mask is not None
        management_action = select_action_index(
            masked_distribution(management_logits, management.management_mask),
            deterministic=True,
        ).item()
        env.apply_action(SchedulingAction.select_cluster(management_action))

        cluster = env.run_until_next_decision()
        assert cluster.current_cluster is not None
        assert cluster.q_j is not None
        assert cluster.visited_flags is not None
        assert cluster.alloc_delta_f is not None
        assert cluster.alloc_mask is not None
        assert cluster.forward_mask is not None
        cluster_logits = networks["cluster_actor"](
            as_tensor(cluster.node_features),
            as_tensor(cluster.cluster_stats),
            as_tensor(cluster.job_features),
            as_tensor(cluster.p_tilde),
            current_cluster=cluster.current_cluster,
            q_j=cluster.q_j,
            visited_flags=as_tensor(cluster.visited_flags),
            alloc_delta_f=as_tensor(cluster.alloc_delta_f),
        )
        cluster_mask = cluster.alloc_mask + cluster.forward_mask
        cluster_action = select_action_index(
            masked_distribution(cluster_logits, cluster_mask),
            deterministic=True,
        ).item()
        return management_action, cluster_action

    expected_actions = argmax_actions(models)
    rng_states = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    training_state = {
        "models": {
            name: deepcopy(model.state_dict())
            for name, model in models.items()
        },
        "optimizers": {
            name: deepcopy(optimizer.state_dict())
            for name, optimizer in optimizers.items()
        },
        "policy_version": 7,
        "update_index": 12,
        "seeds": cfg.to_dict()["seeds"],
        "rng_states": rng_states,
    }
    metadata = {
        "contract_version": CONTRACT_VERSION,
        "config_snapshot": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
        "workload_hash": "fixture-workload-hash",
        "l_scale": cfg.frag.l_scale,
        "l_scale_origin": cfg.frag.l_scale_origin,
        "validation_metrics": {
            "f_eval": 0.25,
            "feasibility_rate": 1.0,
            "deadlock_rate": 0.0,
            "waiting_mean": 2.0,
            "waiting_p95": 3.0,
        },
    }

    checkpoint_path = tmp_path / "latest.pt"
    save_checkpoint(
        checkpoint_path,
        training_state=training_state,
        metadata=metadata,
    )
    restored = load_checkpoint(checkpoint_path)

    assert restored["metadata"] == metadata
    _assert_nested_equal(restored["training_state"]["rng_states"], rng_states)

    restored_models = build_networks(
        cfg.env,
        training_cfg,
        cfg.seeds.network_seed,
    )
    restored_optimizers = make_optimizers(restored_models)
    for name, model in restored_models.items():
        model.load_state_dict(restored["training_state"]["models"][name])
        restored_optimizers[name].load_state_dict(
            restored["training_state"]["optimizers"][name],
        )
        _assert_nested_equal(
            model.state_dict(),
            training_state["models"][name],
        )
        _assert_nested_equal(
            restored_optimizers[name].state_dict(),
            training_state["optimizers"][name],
        )

    assert argmax_actions(restored_models) == expected_actions


def test_tst20_best_checkpoint_uses_validation_priority(tmp_path):
    checkpoint_path = tmp_path / "best.pt"

    def metadata(f_eval, feasibility, deadlock, waiting_mean, waiting_p95):
        return {
            "validation_metrics": {
                "f_eval": f_eval,
                "feasibility_rate": feasibility,
                "deadlock_rate": deadlock,
                "waiting_mean": waiting_mean,
                "waiting_p95": waiting_p95,
            },
        }

    def save_candidate(index, validation):
        return save_best_checkpoint(
            checkpoint_path,
            training_state={"candidate_index": index},
            metadata=validation,
        )

    assert save_candidate(
        0,
        metadata(0.20, 0.8, 0.1, 10.0, 20.0),
    )

    # F_eval wins even if all secondary checks are worse; there are no hard gates.
    assert save_candidate(
        1,
        metadata(0.199998, 0.1, 1.0, 100.0, 200.0),
    )
    assert not save_candidate(
        2,
        metadata(0.200001, 1.0, 0.0, 1.0, 2.0),
    )

    # Within the F_eval tolerance, compare feasibility, then deadlock, then waiting.
    assert save_candidate(
        3,
        metadata(0.1999985, 0.9, 1.0, 100.0, 200.0),
    )
    assert save_candidate(
        4,
        metadata(0.1999986, 0.9, 0.0, 100.0, 200.0),
    )
    assert save_candidate(
        5,
        metadata(0.1999987, 0.9, 0.0, 5.0, 300.0),
    )
    assert save_candidate(
        6,
        metadata(0.1999988, 0.9, 0.0, 5.0, 50.0),
    )
    assert not save_candidate(
        7,
        metadata(0.1999988, 0.9, 0.0, 5.0, 50.0),
    )

    assert load_checkpoint(checkpoint_path)["training_state"]["candidate_index"] == 6
