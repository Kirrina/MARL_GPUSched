import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import SchedulingAction
from gpusched.contracts.enums import DecisionType, PlacementStatus, PolicyId
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.fake_environment import FakeEnvironment
from gpusched.learning.rewards import cluster_forward_reward
from gpusched.learning.rollout import (
    ClusterRollout,
    JobTrajectory,
    ManagementRollout,
    Transition,
    append_completed_trajectory,
    close_job_trajectory,
    n_step_targets,
)


def _transition(decision, policy_id, mask, action):
    return Transition(
        policy_id=policy_id,
        episode_id=decision.episode_id,
        attempt_id=decision.attempt_id,
        job_id=decision.job_id,
        actor_observation=decision.job_features,
        critic_state=decision.cluster_stats,
        action_mask=list(mask),
        action=action,
        log_prob=0.0,
        value_pred=0.0,
    )


# TST13: SELECT_CLUSTER, FORWARD và ALLOCATE tạo đúng 1 bước M và 2 bước C.
# Buffer chỉ nhận attempt đã đóng. Decision của job tiếp theo chưa tăng batch.
def test_tst13_one_management_many_cluster_transitions():
    cfg = ExperimentConfig()
    env = FakeEnvironment(cfg, seed=7)
    env.reset([
        JobRecord(1, 0.0, 2, 4, 16, 3.0),
        JobRecord(2, 1.0, 1, 2, 8, 3.0),
    ])
    management = ManagementRollout()
    cluster = ClusterRollout()

    decision = env.run_until_next_decision()
    assert decision.decision_type == DecisionType.MANAGEMENT
    eligible = [k for k, row in enumerate(decision.eligible_nodes) if any(row)]
    source, target = eligible[:2]

    traj = JobTrajectory(decision.episode_id, decision.attempt_id, decision.job_id)
    traj.management = _transition(decision, PolicyId.MANAGEMENT, decision.management_mask, source)
    selected = env.apply_action(SchedulingAction.select_cluster(source))
    assert selected.status == PlacementStatus.OK

    decision = env.run_until_next_decision()
    mask = decision.alloc_mask + decision.forward_mask
    step = _transition(decision, PolicyId.CLUSTER_SHARED, mask, len(decision.alloc_mask) + target)
    forwarded = env.apply_action(SchedulingAction.forward(target))
    assert forwarded.status == PlacementStatus.OK
    assert forwarded.is_forced is False
    step.reward = cluster_forward_reward(forwarded, cfg.reward)
    traj.cluster_steps.append(step)

    assert traj.management.reward is None
    with pytest.raises(ValueError, match="completed trajectory"):
        append_completed_trajectory(traj, management, cluster, cfg.reward)
    assert management.transitions == cluster.transitions == []

    decision = env.run_until_next_decision()
    node = decision.alloc_mask.index(True)
    mask = decision.alloc_mask + decision.forward_mask
    traj.cluster_steps.append(_transition(decision, PolicyId.CLUSTER_SHARED, mask, node))
    allocated = env.apply_action(SchedulingAction.allocate(node))
    close_job_trajectory(traj, allocated, cfg.reward)
    append_completed_trajectory(traj, management, cluster, cfg.reward)

    assert traj.closed
    assert len(management.transitions) == 1
    assert len(cluster.transitions) == 2
    expected_management = -allocated.placement_cost - cfg.reward.lambda_m
    assert management.transitions[0].reward == pytest.approx(expected_management)
    assert [step.reward for step in cluster.transitions] == pytest.approx(
        [-cfg.reward.beta, -allocated.placement_cost],
    )
    assert management.transitions[0].discount_to_next == cfg.reward.gamma_global
    assert [step.discount_to_next for step in cluster.transitions] == [1.0, cfg.reward.gamma_global]

    next_decision = env.run_until_next_decision()
    assert next_decision.decision_type == DecisionType.MANAGEMENT
    assert next_decision.attempt_id != traj.attempt_id
    assert len(management.transitions) == 1
    assert len(cluster.transitions) == 2

    management.clear()
    cluster.clear()
    assert management.transitions == cluster.transitions == []


# TST14: Reward 1 và 2 cùng attempt. Reward 3 thuộc attempt kế.
# Cuối batch dùng bootstrap. Gặp done thì dừng ngay.
def test_tst14_mixed_discount_nstep():
    rewards = [1.0, 2.0, 3.0]
    discounts = [1.0, 0.5, 0.5]
    values = [10.0, 20.0, 30.0]
    dones = [False, False, False]

    assert n_step_targets(rewards, discounts, dones, values, 8.0, n=1) == pytest.approx(
        [18.0, 17.0, 7.0],
    )
    assert n_step_targets(rewards, discounts, dones, values, 8.0, n=2) == pytest.approx(
        [6.5, 5.5, 7.0],
    )
    assert n_step_targets(rewards, discounts, [False, False, True], values, 8.0, n=2) == pytest.approx(
        [4.5, 3.5, 3.0],
    )
    assert n_step_targets(rewards, discounts, [False, True, False], values, 8.0, n=2) == pytest.approx(
        [3.0, 2.0, 7.0],
    )