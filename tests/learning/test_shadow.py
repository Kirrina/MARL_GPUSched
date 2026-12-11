from dataclasses import replace

import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import SchedulingAction, Terminal
from gpusched.contracts.enums import PlacementStatus
from gpusched.contracts.event_log import InMemoryEventLog
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.networks import build_networks
from gpusched.learning.shadow import BootstrapValues, bootstrap_values
from gpusched.sim.simulator import EventSimulator

torch = pytest.importorskip("torch")


@pytest.fixture
def policies():
    cfg = ExperimentConfig()
    models = build_networks(cfg.env, cfg.training, cfg.seeds.network_seed)
    with torch.no_grad():
        for name, value in (("management_critic", 1.25), ("cluster_critic", -0.5)):
            output_layer = models[name].value[-1]
            output_layer.weight.zero_()
            output_layer.bias.fill_(value)
    return models


@pytest.mark.parametrize("mode", ["sample", "argmax"])
def test_qd2_shadow_does_not_touch_real(mode, policies):
    cfg = ExperimentConfig()
    cfg = replace(cfg, training=replace(cfg.training, shadow_action_mode=mode))
    log = InMemoryEventLog()
    sim = EventSimulator(cfg, log)
    sim.reset([
        JobRecord(0, 0.0, 1, 2, 8, 2.0),
        JobRecord(1, 4.0, 1, 2, 8, 1.0),
    ])

    # End the batch after the first allocation, before COMPLETE and the next ARRIVAL.
    sim.run_until_next_decision()
    assert sim.apply_action(SchedulingAction.select_cluster(0)).status == PlacementStatus.OK
    sim.run_until_next_decision()
    assert sim.apply_action(SchedulingAction.allocate(0)).status == PlacementStatus.OK

    rng = torch.Generator(device=cfg.training.device).manual_seed(cfg.seeds.policy_seed)
    rng_before = rng.get_state().clone()
    fingerprint_before = sim.state_fingerprint()
    log_before = [record.to_json() for record in log.records]

    assert bootstrap_values(sim, policies, cfg, rng) == BootstrapValues(1.25, -0.5)
    assert sim.state_fingerprint() == fingerprint_before
    assert torch.equal(rng.get_state(), rng_before)
    assert [record.to_json() for record in log.records] == log_before


def test_tst14_terminal_bootstrap_zero():
    cfg = ExperimentConfig()
    sim = EventSimulator(cfg)
    sim.reset([])
    rng = torch.Generator(device=cfg.training.device)

    assert bootstrap_values(sim, {}, cfg, rng) == BootstrapValues(0.0, 0.0)


def test_tst14_terminal_after_management_keeps_management_value(monkeypatch, policies):
    cfg = ExperimentConfig()
    cfg = replace(cfg, training=replace(cfg.training, shadow_action_mode="argmax"))
    sim = EventSimulator(cfg)
    sim.reset([JobRecord(0, 0.0, 1, 2, 8, 1.0)])

    # Inject a terminal after the shadow receives its Management action.
    shadow = sim.clone()
    management = shadow.run_until_next_decision()
    decisions = iter((management, Terminal(episode_id=0, sim_time=0.0)))
    monkeypatch.setattr(shadow, "run_until_next_decision", lambda: next(decisions))
    monkeypatch.setattr(sim, "clone", lambda: shadow)
    management_policies = {
        "management_actor": policies["management_actor"],
        "management_critic": policies["management_critic"],
    }

    assert bootstrap_values(sim, management_policies, cfg, rng=None) == BootstrapValues(1.25, 0.0)
