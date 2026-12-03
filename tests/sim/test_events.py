"""Cum 1. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest
from gpusched.contracts.config import EnvironmentConfig
from gpusched.contracts.env_schema import Job
from gpusched.sim.events import EventPriority, EventQueue, ExecutionManager
from gpusched.sim.models import ResourceModel

def test_tst12_unit_complete_before_arrival_same_time():
    """TST12-unit: Cung timestamp: COMPLETE truoc ARRIVAL; seq tat dinh; pop_batch lay du mot timestamp"""
    events = EventQueue()
    later = events.push(12.0, EventPriority.COMPLETE, job_id=4)
    arrival = events.push(10.0, EventPriority.ARRIVAL, job_id=3)
    first = events.push(10.0, EventPriority.COMPLETE, job_id=2)
    second = events.push(10.0, EventPriority.COMPLETE, job_id=1)

    assert events.peek_time() == 10.0
    assert events.pop_batch() == [first, second, arrival]

    assert events.peek_time() == 12.0
    assert events.pop_batch() == [later]
    assert events.peek_time() is None
    assert events.pop_batch() == []

def test_tst12_unit_release_at_alloc_plus_duration():
    """TST12-unit: ExecutionManager.start tai t => COMPLETE tai t + duration; finish tra gpu_free_after dung"""
    model = ResourceModel(EnvironmentConfig())
    events = EventQueue()
    execution = ExecutionManager(model, events)
    job = Job(1, 0.0, 2, 4, 8, 3.5)

    assert execution.start(job, k=0, n=1, now=10.0) == 13.5
    node = model.clusters[0].nodes[1]
    assert (node.gpu_free, node.cpu_free, node.ram_free) == (2, 12, 56)

    assert events.peek_time() == 13.5
    complete, = events.pop_batch()
    assert (complete.time, complete.priority, complete.job_id) == (
        13.5, EventPriority.COMPLETE, job.job_id,
    )
    assert (node.gpu_free, node.cpu_free, node.ram_free) == (2, 12, 56)

    assert execution.finish(complete) == (0, 1, 4)
    assert (node.gpu_free, node.cpu_free, node.ram_free) == (4, 16, 64)

    with pytest.raises(ValueError):
        execution.finish(complete)

    model.check_invariants()
