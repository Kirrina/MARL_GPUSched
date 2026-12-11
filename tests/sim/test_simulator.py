from gpusched.contracts.config import EnvironmentConfig, ExperimentConfig
from gpusched.contracts.decision import SchedulingAction, Terminal
from gpusched.contracts.enums import DecisionType, EventType, JobStatus, PlacementStatus
from gpusched.contracts.event_log import InMemoryEventLog, EventLogWriter, NullEventLog, read_event_log
from gpusched.contracts.runner import run_episode
from gpusched.contracts.validators import check_decision_point
from gpusched.contracts.workload_file import JobRecord
from gpusched.sim.simulator import EventSimulator
from gpusched.workload.synthetic import generate_synthetic
from gpusched.contracts.clone_check import check_clone_contract


class _FirstFitStub:
    name = "first-fit-stub"

    def reset(self, seed):
        pass

    def select_action(self, decision):
        if decision.decision_type == DecisionType.MANAGEMENT:
            cluster = next(k for k, row in enumerate(decision.eligible_nodes) if any(row))
            return SchedulingAction.select_cluster(cluster)
        if any(decision.alloc_mask):
            return SchedulingAction.allocate(decision.alloc_mask.index(True))
        return SchedulingAction.forward(decision.forward_mask.index(True))


def _apply_ok(sim, action):
    result = sim.apply_action(action)
    assert result.status == PlacementStatus.OK
    return result


# TST03: Hai node hết CPU nhưng còn GPU. Job chờ bị defer và khóa.
# Gate không sinh decision tại t=1. Job khóa được cấp phát khi có COMPLETE tại t=5.
def test_tst03_gate_only_no_decision():
    cfg = ExperimentConfig(env=EnvironmentConfig(
        num_clusters=2, nodes_per_cluster=1, max_defer=1,
    ))
    log = InMemoryEventLog()
    sim = EventSimulator(cfg, log)
    sim.reset([
        JobRecord(0, 0.0, 1, 16, 4, 5.0),
        JobRecord(1, 0.0, 1, 16, 4, 8.0),
        JobRecord(2, 1.0, 1, 16, 4, 2.0),
        JobRecord(3, 1.0, 1, 16, 4, 2.0),
    ])

    decisions = []
    run_episode(sim, _FirstFitStub(), on_step=lambda dp, action, result: decisions.append(dp))
    assert all(dp.sim_time != 1.0 for dp in decisions)

    job2 = [dp for dp in decisions if dp.job_id == 2]
    assert [dp.decision_type for dp in job2] == [DecisionType.MANAGEMENT, DecisionType.CLUSTER]
    assert all(dp.sim_time == 5.0 for dp in job2)

    defer, = [rec for rec in log.records if rec.event_type == EventType.DEFER and rec.job_id == 2]
    assert (defer.time, defer.defer_count) == (1.0, 1)
    assert (defer.n_g, defer.n_blocked, defer.cpu_ram_blocked_ratio) == (2, 2, 1.0)

    lock_events = [
        (rec.time, rec.event_type) for rec in log.records
        if rec.job_id == 2 and rec.event_type in (EventType.PRIORITY_LOCK_ON, EventType.PRIORITY_LOCK_OFF)
    ]
    assert lock_events == [(1.0, EventType.PRIORITY_LOCK_ON), (5.0, EventType.PRIORITY_LOCK_OFF)]


# TST12: Job 0 cấp phát tại t=2, hoàn thành tại t=5 cùng lúc hai job mới đến.
# COMPLETE đứng trước hai ARRIVAL. Cả hai job mới được xét trong cùng lượt quét.
def test_tst12_release_exact_time_integration():
    cfg = ExperimentConfig(env=EnvironmentConfig(num_clusters=2, nodes_per_cluster=1))
    log = InMemoryEventLog()
    sim = EventSimulator(cfg, log)
    sim.reset([
        JobRecord(0, 2.0, 4, 4, 16, 3.0),
        JobRecord(1, 5.0, 4, 4, 16, 2.0),
        JobRecord(2, 5.0, 4, 4, 16, 3.0),
    ])

    for job_id, time in ((0, 2.0), (1, 5.0), (2, 5.0)):
        management = sim.run_until_next_decision()
        assert (management.job_id, management.sim_time) == (job_id, time)
        assert _apply_ok(sim, SchedulingAction.select_cluster(0)).initial_cluster == 0

        cluster = sim.run_until_next_decision()
        if job_id == 2:
            assert cluster.alloc_mask == [False]
            assert _apply_ok(sim, SchedulingAction.forward(1)).is_forced
            assert sim.run_until_next_decision().current_cluster == 1
        else:
            assert cluster.alloc_mask == [True]

        assert _apply_ok(sim, SchedulingAction.allocate(0)).attempt_closed

    assert isinstance(sim.run_until_next_decision(), Terminal)
    at_five = [rec for rec in log.records if rec.time == 5.0]
    assert [(rec.event_type, rec.job_id) for rec in at_five[:3]] == [
        (EventType.COMPLETE, 0), (EventType.ARRIVAL, 1), (EventType.ARRIVAL, 2),
    ]
    assert at_five[0].gpu_free_after == cfg.env.gpu_per_node

    forwarded, = [rec for rec in at_five if rec.event_type == EventType.FORWARD]
    assert (forwarded.job_id, forwarded.cluster, forwarded.forward_index, forwarded.is_forced) == (2, 1, 1, True)

    for allocated in (rec for rec in at_five if rec.event_type == EventType.ALLOCATE):
        assert allocated.gpu_free_after == 0


# EPISODE: FirstFit chạy syn_065_s0 tới Terminal.
# Mỗi bước kiểm hợp đồng DecisionPoint và bất biến tài nguyên.
def test_episode_full_episode_to_terminal():
    cfg = ExperimentConfig()
    log = InMemoryEventLog()
    sim = EventSimulator(cfg, log)
    _, jobs = generate_synthetic(
        cfg, n_jobs=cfg.env.episode_jobs_n, offered_load=0.65, seed=0, workload_id="syn_065_s0",
    )
    sim.reset(jobs, episode_id=7)

    def check_step(decision, action, result):
        assert check_decision_point(decision, cfg.env, cfg.frag) == []
        assert not result.requeued
        sim._model.check_invariants()

    terminal, steps = run_episode(sim, _FirstFitStub(), on_step=check_step)
    assert terminal.episode_id == 7
    assert steps == 2 * len(jobs)
    assert all(job.status == JobStatus.COMPLETED for job in sim._jobs.values())
    assert all(job.retry_count == 0 for job in sim._jobs.values())
    sim._model.check_invariants()
    assert not sim._model.owner
    assert not sim._queue.state.order

    expected_jobs = sorted(job.job_id for job in jobs)
    for kind in (EventType.ARRIVAL, EventType.SELECT_CLUSTER, EventType.ALLOCATE, EventType.COMPLETE):
        assert sorted(rec.job_id for rec in log.records if rec.event_type == kind) == expected_jobs

    for record in log.records:
        if record.event_type in (EventType.ALLOCATE, EventType.COMPLETE):
            assert 0 <= record.gpu_free_after <= cfg.env.gpu_per_node
        if record.event_type in (EventType.DEFER, EventType.SELECT_CLUSTER):
            assert record.n_g is not None and record.n_blocked is not None
            expected_ratio = record.n_blocked / record.n_g if record.n_g else None
            assert record.cpu_ram_blocked_ratio == expected_ratio

    assert [rec.time for rec in log.records] == sorted(rec.time for rec in log.records)


# TST21: Clone giữa một attempt đang dở.
# Chạy hai bản sao độc lập rồi so fingerprint với bản gốc sau khi chạy tiếp.
def test_tst21_clone_contract():
    cfg = ExperimentConfig()
    _, jobs = generate_synthetic(
        cfg, n_jobs=30, offered_load=0.65, seed=0, workload_id="tst21",
    )

    errors = check_clone_contract(
        lambda: EventSimulator(cfg), _FirstFitStub, jobs, warmup_decisions=21,
    )

    assert errors == []


# TST22: Clone khi file log của bản gốc còn mở.
# Chạy shadow tới Terminal. File gốc vẫn chỉ có ARRIVAL do bản gốc ghi.
def test_tst22_clone_shadow_no_log(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventLogWriter(path) as log:
        sim = EventSimulator(ExperimentConfig(), log)
        sim.reset([JobRecord(0, 0.0, 2, 4, 16, 3.0)], episode_id=7)
        decision = sim.run_until_next_decision()
        assert decision.decision_type == DecisionType.MANAGEMENT

        shadow = sim.clone()
        assert shadow.is_shadow
        assert isinstance(shadow.event_log, NullEventLog)

        terminal, steps = run_episode(shadow, _FirstFitStub())
        assert steps == 2
        assert terminal.episode_id == decision.episode_id == 7
        assert sim.run_until_next_decision() is decision

    records = list(read_event_log(path))
    assert [(record.event_type, record.job_id) for record in records] == [
        (EventType.ARRIVAL, 0),
    ]
