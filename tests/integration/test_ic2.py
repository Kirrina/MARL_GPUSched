from dataclasses import replace

import pytest

from gpusched.contracts.config import EnvironmentConfig, ExperimentConfig
from gpusched.contracts.decision import Terminal
from gpusched.contracts.enums import EventType
from gpusched.contracts.event_log import InMemoryEventLog
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.trainer import A2CTrainer
from gpusched.sim.simulator import EventSimulator

torch = pytest.importorskip("torch")


def test_ic2_one_episode_end_to_end():
    env = EnvironmentConfig(num_clusters=2, nodes_per_cluster=1)
    base_cfg = ExperimentConfig(env=env)

    with pytest.raises(RuntimeError, match="l_scale"):
        A2CTrainer(base_cfg)

    cfg = replace(
        base_cfg,
        frag=replace(
            base_cfg.frag,
            l_scale=1.0,
            l_scale_origin="calibrated_random_valid",
        ),
        reward=replace(base_cfg.reward, values_signed_off=True),
        training=replace(base_cfg.training, rollout_macro_batch=2),
    )

    jobs = [
        JobRecord(job_id, 0.0, 1, 2, 8, 3.0)
        for job_id in range(3)
    ]
    event_log = InMemoryEventLog()
    sim = EventSimulator(cfg, event_log)
    sim.reset(jobs, episode_id=17)
    trainer = A2CTrainer(cfg)

    first_update = trainer.train_one_update(sim)
    second_update = trainer.train_one_update(sim)

    assert first_update["completed_attempts"] == 2.0
    assert second_update["completed_attempts"] == 1.0
    assert trainer.policy_version == 2
    assert len([record for record in event_log.records if record.event_type == EventType.ALLOCATE]) == 3
    assert isinstance(sim.clone().run_until_next_decision(), Terminal)

    expected_diagnostics = {
        "management_entropy",
        "cluster_entropy",
        "management_valid_actions",
        "cluster_valid_actions",
        "management_explained_variance",
        "cluster_explained_variance",
        "forward_rate",
        "delta_l_clip_rate",
        "initial_c_star_mean",
        "final_cost_mean_for_valid_initial",
        "final_minus_initial_cost_mean",
    }
    assert expected_diagnostics <= first_update.keys()
    assert expected_diagnostics <= second_update.keys()
