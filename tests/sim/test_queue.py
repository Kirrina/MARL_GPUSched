from gpusched.contracts.config import EnvironmentConfig
from gpusched.contracts.enums import EventType, JobStatus
from gpusched.contracts.env_schema import Job
from gpusched.sim.models import ResourceModel
from gpusched.sim.queue import ManagementGate, Outcome, QueueController


# TST03-unit: Lấp toàn bộ GPU rồi giải phóng một node.
# Gate chặn job khi hết chỗ và cho qua khi node đủ tài nguyên.
def test_tst03_unit_gate_blocks_without_rl():
    env = EnvironmentConfig(num_clusters=2, nodes_per_cluster=1)
    model = ResourceModel(env)
    model.allocate(Job(0, 0.0, 4, 4, 8, 3.0), 0, 0)
    model.allocate(Job(1, 0.0, 4, 4, 8, 3.0), 1, 0)
    waiting = Job(2, 0.0, 2, 4, 8, 3.0)

    assert not ManagementGate.globally_eligible(model, waiting)
    assert not ManagementGate.impossible_even_when_empty(model, waiting)
    model.release(0)
    assert ManagementGate.globally_eligible(model, waiting)


# TST09: Dời A xuống đuôi, rồi cấp phát B và C trong cùng lượt quét.
# A chỉ được xét lại ở lượt sau và giữ nguyên số defer khi chờ một mình.
def test_tst09_one_sweep_once_per_job():
    a = Job(0, 0.0, 4, 4, 8, 3.0)
    b = Job(1, 0.0, 1, 4, 8, 3.0)
    c = Job(2, 0.0, 2, 4, 8, 3.0)
    queue = QueueController(EnvironmentConfig(), {0: a, 1: b, 2: c})
    for job_id in (0, 1, 2):
        queue.enqueue(job_id)

    queue.begin_sweep()
    assert queue.next_job() == 0
    defer, = queue.report(0, Outcome.INELIGIBLE, 0.0)
    assert queue.state.order == [1, 2, 0]
    assert queue.waiting_gpu_reqs(exclude=0) == [1, 2]
    assert defer.event_type == EventType.DEFER
    assert (defer.queue_len, defer.queue_len_by_gpu) == (3, (1, 1, 1))

    for job_id in (1, 2):
        assert queue.next_job() == job_id
        assert queue.report(job_id, Outcome.ALLOCATED, 0.0) == []
    assert queue.next_job() is None

    queue.begin_sweep()
    assert queue.next_job() == 0
    assert queue.report(0, Outcome.INELIGIBLE, 1.0) == []
    assert queue.next_job() is None
    assert queue.state.order == [0]
    assert (a.defer_count, a.retry_count) == (1, 0)


# TST10: A đã sát ngưỡng defer. Lần từ chối tiếp theo khóa A ở đầu hàng.
# B phải chờ tới khi A được cấp phát và khóa được gỡ.
def test_tst10_priority_lock():
    env = EnvironmentConfig()
    a = Job(0, 0.0, 4, 4, 8, 3.0, defer_count=env.max_defer - 1)
    b = Job(1, 0.0, 1, 4, 8, 3.0)
    queue = QueueController(env, {0: a, 1: b})
    queue.enqueue(0)
    queue.enqueue(1)

    queue.begin_sweep()
    assert queue.next_job() == 0
    events = queue.report(0, Outcome.INELIGIBLE, 0.0)
    assert [event.event_type for event in events] == [
        EventType.DEFER,
        EventType.PRIORITY_LOCK_ON,
    ]
    assert queue.state.priority_lock_job_id == 0
    assert queue.state.order == [0, 1]
    assert queue.next_job() is None

    queue.begin_sweep()
    assert queue.next_job() == 0
    assert queue.report(0, Outcome.INELIGIBLE, 1.0) == []
    assert queue.next_job() is None
    assert (a.defer_count, a.retry_count) == (env.max_defer, 0)

    queue.begin_sweep()
    assert queue.next_job() == 0
    unlock, = queue.report(0, Outcome.ALLOCATED, 2.0)
    assert unlock.event_type == EventType.PRIORITY_LOCK_OFF
    assert (unlock.queue_len, unlock.queue_len_by_gpu) == (1, (1, 0, 0))
    assert queue.state.priority_lock_job_id is None
    assert queue.next_job() == 1


# TST11: Chèn job cần nhiều GPU hơn sức chứa của một node trống.
# Job bị đánh dấu UNSCHEDULABLE, rời hàng đợi và job sau vẫn được xét.
def test_tst11_unschedulable_injected():
    env = EnvironmentConfig()
    impossible = Job(0, 0.0, env.gpu_per_node + 1, 4, 8, 3.0)
    waiting = Job(1, 0.0, 1, 4, 8, 3.0)
    queue = QueueController(env, {0: impossible, 1: waiting})
    queue.enqueue(0)
    queue.enqueue(1)
    queue.begin_sweep()

    assert queue.next_job() == 0
    assert ManagementGate.impossible_even_when_empty(ResourceModel(env), impossible)
    event, = queue.report(0, Outcome.UNSCHEDULABLE, 0.0)
    assert event.event_type == EventType.UNSCHEDULABLE
    assert event.job_id == 0
    assert impossible.status == JobStatus.UNSCHEDULABLE
    assert (event.queue_len, event.queue_len_by_gpu) == (1, (1, 0, 0))
    assert queue.state.order == [1]
    assert queue.next_job() == 1