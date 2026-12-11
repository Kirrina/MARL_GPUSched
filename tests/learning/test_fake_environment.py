import pytest

from gpusched.contracts.clone_check import check_clone_contract
from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.decision import SchedulingAction, Terminal
from gpusched.contracts.enums import PlacementStatus
from gpusched.contracts.validators import check_decision_point
from gpusched.contracts.workload_file import JobRecord
from gpusched.learning.fake_environment import FakeEnvironment


def make_jobs():
    return [
        JobRecord(1, 0.0, 2, 4, 16, 3.0),
        JobRecord(2, 1.0, 1, 2, 8, 3.0),
    ]


@pytest.mark.parametrize("forced", [True, False])
def test_forward_then_allocate(forced):
    cfg = ExperimentConfig()
    env = FakeEnvironment(cfg, seed=7)
    jobs = make_jobs()[:1]

    env.reset(jobs)
    management = env.run_until_next_decision()
    assert check_decision_point(management, cfg.env, cfg.frag) == []

    # Reset cùng seed phải tạo lại đúng quyết định đầu tiên.
    env.reset(jobs)
    assert env.run_until_next_decision() == management

    eligible = [
        cluster for cluster, row in enumerate(management.eligible_nodes)
        if any(row)
    ]
    blocked = next(
        cluster for cluster, row in enumerate(management.eligible_nodes)
        if not any(row)
    )
    source = blocked if forced else eligible[0]
    target = eligible[1]

    selected = env.apply_action(SchedulingAction.select_cluster(source))
    assert selected.status == PlacementStatus.OK
    cluster_decision = env.run_until_next_decision()
    assert check_decision_point(cluster_decision, cfg.env, cfg.frag) == []

    before = env.state_fingerprint()
    invalid = env.apply_action(SchedulingAction.forward(source))
    assert invalid.status == PlacementStatus.INVALID
    assert env.state_fingerprint() == before

    forwarded = env.apply_action(SchedulingAction.forward(target))
    assert forwarded.status == PlacementStatus.OK
    assert forwarded.is_forced is forced
    assert forwarded.forward_index == 1

    destination = env.run_until_next_decision()
    assert check_decision_point(destination, cfg.env, cfg.frag) == []
    assert destination.current_cluster == target
    assert destination.q_j == pytest.approx(0.5)

    node = destination.alloc_mask.index(True)
    allocated = env.apply_action(SchedulingAction.allocate(node))
    assert allocated.status == PlacementStatus.OK
    assert allocated.initial_cluster == source
    assert allocated.final_cluster == target
    assert allocated.final_node == node
    assert allocated.attempt_closed
    assert isinstance(env.run_until_next_decision(), Terminal)


class FirstEligibleScheduler:
    name = "first_eligible"

    def reset(self, seed):
        pass

    def select_action(self, decision):
        if decision.management_mask is not None:
            cluster = next(
                cluster for cluster, row in enumerate(decision.eligible_nodes)
                if any(row)
            )
            return SchedulingAction.select_cluster(cluster)

        return SchedulingAction.allocate(decision.alloc_mask.index(True))


def test_clone_contract():
    assert check_clone_contract(
        make_sim=lambda: FakeEnvironment(ExperimentConfig(), seed=7),
        make_scheduler=FirstEligibleScheduler,
        jobs=make_jobs(),
        warmup_decisions=1,
    ) == []