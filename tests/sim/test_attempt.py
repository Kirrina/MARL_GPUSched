from copy import deepcopy

from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.decision import SchedulingAction
from gpusched.contracts.enums import JobStatus, PlacementStatus
from gpusched.contracts.env_schema import Job
from gpusched.sim.attempt import AttemptState, apply
from gpusched.sim.cost import CostFeatureCalculator
from gpusched.sim.models import ResourceModel
from gpusched.sim.observations import ObservationBuilder
from gpusched.sim.queue import ManagementGate, QueueController


def _build_attempt(model, job, attempt_id=7):
    frag = FragmentationConfig()
    cost = CostFeatureCalculator(model.env, frag)
    builder = ObservationBuilder(model.env, frag, cost)
    p_tilde = cost.snapshot_p_tilde([])
    candidates = cost.candidate_costs(job, model, p_tilde)
    state = AttemptState(job.job_id, attempt_id, p_tilde)
    ids = dict(episode_id=0, attempt_id=attempt_id, sim_time=0.0)
    management = builder.build_management(model, job, p_tilde, candidates, **ids)

    def cluster_decision():
        return builder.build_cluster(
            model, job, p_tilde, candidates,
            current=state.current_cluster, visited=state.visited,
            forward_count=state.forward_count, **ids,
        )

    return state, management, cluster_decision, candidates

# TST05: Cluster 0 thiếu GPU, CPU hoặc RAM trên từng node nên phải Forward sang 1.
# Cluster 1 có node hợp lệ nên Forward sang 2 là proactive. Allocate chốt vị trí và cost.
def test_tst05_cluster_masks_and_forced_flag():
    model = ResourceModel(EnvironmentConfig(nodes_per_cluster=3))
    job = Job(42, 0.0, 2, 4, 16, 3.0)

    # Mỗi node ở cluster 0 thiếu đúng một loại tài nguyên.
    for node, (gpu, cpu, ram) in enumerate([(4, 1, 1), (1, 16, 1), (1, 1, 64)]):
        model.allocate(Job(node, 0.0, gpu, cpu, ram, 3.0), 0, node)

    model.allocate(Job(3, 0.0, 1, 1, 64, 3.0), 1, 0)
    state, management, cluster_decision, candidates = _build_attempt(model, job)

    selected = apply(state, management, SchedulingAction.select_cluster(0))
    assert selected.status == PlacementStatus.OK
    decision = cluster_decision()
    assert decision.alloc_mask == [False, False, False]
    assert decision.forward_mask == [False, True, True]

    forced = apply(state, decision, SchedulingAction.forward(1))
    assert forced.status == PlacementStatus.OK
    assert (forced.is_forced, forced.forward_index) == (True, 1)
    decision = cluster_decision()
    assert decision.alloc_mask == [False, True, True]
    assert decision.forward_mask == [False, False, True]

    proactive = apply(state, decision, SchedulingAction.forward(2))
    assert proactive.status == PlacementStatus.OK
    assert (proactive.is_forced, proactive.forward_index) == (False, 2)

    placement_cost = candidates[2, 1][2]
    allocated = apply(state, cluster_decision(), SchedulingAction.allocate(1), placement_cost)
    assert allocated.status == PlacementStatus.OK
    assert allocated.attempt_closed
    assert (allocated.initial_cluster, allocated.final_cluster, allocated.final_node) == (0, 2, 1)
    assert (allocated.job_id, allocated.attempt_id) == (job.job_id, state.attempt_id)
    assert allocated.placement_cost == placement_cost

# TST06: Đi qua đủ K cluster rồi thử Forward thêm để kiểm giới hạn K-1.
# Attempt mới reset số lần Forward và chỉ đánh dấu cluster vừa chọn.
def test_tst06_forward_bound_reset():
    env = EnvironmentConfig()
    model = ResourceModel(env)
    job = Job(42, 0.0, 2, 4, 16, 3.0)
    state, management, cluster_decision, candidates = _build_attempt(model, job)

    assert apply(state, management, SchedulingAction.select_cluster(0)).status == PlacementStatus.OK
    for target in range(1, env.num_clusters):
        result = apply(state, cluster_decision(), SchedulingAction.forward(target))
        assert result.status == PlacementStatus.OK
        assert result.forward_index == target

    decision = cluster_decision()
    assert decision.forward_mask == [False] * env.num_clusters
    assert apply(state, decision, SchedulingAction.forward(0)).status == PlacementStatus.INVALID
    assert state.forward_count == env.forward_count_max
    assert state.visited == [True] * env.num_clusters
    result = apply(state, decision, SchedulingAction.allocate(0), candidates[2, 0][2])
    assert result.attempt_closed

    next_job = Job(43, 0.0, 2, 4, 16, 3.0)
    fresh, management, cluster_decision, _ = _build_attempt(model, next_job, attempt_id=8)
    assert apply(fresh, management, SchedulingAction.select_cluster(2)).status == PlacementStatus.OK
    assert fresh.forward_count == 0
    assert fresh.visited == [False, False, True]
    assert cluster_decision().forward_mask == [True, True, False]

# TST19: Gate cho qua vì cluster 1 còn chỗ, dù cluster 0 và 2 đều kín.
# Chọn cluster 0, Forward sang 1 rồi Allocate. Cả ba bước đều giữ requeued=False.
def test_tst19_requeue_dormant():
    model = ResourceModel(EnvironmentConfig(nodes_per_cluster=1))
    job = Job(42, 0.0, 2, 4, 16, 3.0)
    model.allocate(Job(0, 0.0, 4, 1, 1, 3.0), 0, 0)
    model.allocate(Job(1, 0.0, 4, 1, 1, 3.0), 2, 0)
    assert ManagementGate.globally_eligible(model, job)

    state, management, cluster_decision, candidates = _build_attempt(model, job)
    selected = apply(state, management, SchedulingAction.select_cluster(0))
    decision = cluster_decision()
    assert decision.alloc_mask == [False]
    assert decision.forward_mask == [False, True, False]

    forwarded = apply(state, decision, SchedulingAction.forward(1))
    allocated = apply(state, cluster_decision(), SchedulingAction.allocate(0), candidates[1, 0][2])
    for result in (selected, forwarded, allocated):
        assert result.status == PlacementStatus.OK
        assert not result.requeued
    assert not selected.attempt_closed
    assert not forwarded.attempt_closed
    assert allocated.attempt_closed


# Requeue dự phòng giữ job trong hàng chờ và dùng ngân sách retry riêng.
def test_attempt_requeue_keeps_retry_separate_from_gate_defer():
    job = Job(0, 0.0, 2, 4, 16, 3.0, status=JobStatus.SCHEDULING)
    other = Job(1, 0.0, 2, 4, 16, 3.0)
    queue = QueueController(EnvironmentConfig(max_retry=2), {0: job, 1: other})
    queue.enqueue(0)
    queue.enqueue(1)
    queue.begin_sweep()

    assert queue.next_job() == 0
    assert queue.requeue_attempt(0)
    assert queue.state.order == [1, 0]
    assert job.status == JobStatus.WAITING
    assert (job.retry_count, job.defer_count) == (1, 0)
    assert queue.next_job() == 1
    assert queue.next_job() is None

    queue.begin_sweep()
    assert queue.next_job() == 1
    assert queue.next_job() == 0
    assert not queue.requeue_attempt(0)
    assert job.retry_count == 2
    assert job.defer_count == 0

# INVALID: Thử Forward về cluster hiện tại và Allocate vào node thiếu GPU.
# Cả hai action trả INVALID và giữ nguyên AttemptState.
def test_invalid_invalid_action_no_mutation():
    model = ResourceModel(EnvironmentConfig(nodes_per_cluster=1))
    model.allocate(Job(0, 0.0, 4, 1, 1, 3.0), 0, 0)
    job = Job(42, 0.0, 2, 4, 16, 3.0)
    state, management, cluster_decision, _ = _build_attempt(model, job)
    assert apply(state, management, SchedulingAction.select_cluster(0)).status == PlacementStatus.OK

    decision = cluster_decision()
    before = deepcopy(state)
    for action in (SchedulingAction.forward(0), SchedulingAction.allocate(0)):
        result = apply(state, decision, action)
        assert result.status == PlacementStatus.INVALID
        assert result.kind == action.action_type
        assert result.error
        assert not result.attempt_closed
        assert state == before
