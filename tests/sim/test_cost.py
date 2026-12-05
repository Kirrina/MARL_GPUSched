import math

import pytest

from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.decision import C_STAR_SENTINEL
from gpusched.contracts.env_schema import Job
from gpusched.sim.cost import CostFeatureCalculator
from gpusched.sim.models import ResourceModel


# TST07: Chụp p_tilde, rồi cập nhật EMA bằng một job mới.
# Snapshot cũ vẫn cho delta F đúng trên node trống và node còn 3 GPU.
def test_tst07_p_tilde_snapshot_and_cost_signs():
    env = EnvironmentConfig()
    calc = CostFeatureCalculator(env, FragmentationConfig(p_init=(0.2, 0.2, 0.6)))
    model = ResourceModel(env)
    model.allocate(Job(0, 0.0, 1, 4, 8, 3.0), 0, 0)
    resources_before = model.nodes_free()

    assert calc.snapshot_p_tilde([]) == calc.p
    snapshot = calc.snapshot_p_tilde([4, 4])
    calc.on_arrival(1)
    assert calc.p == pytest.approx((0.24, 0.19, 0.57))
    assert snapshot == pytest.approx((0.1, 0.1, 0.8))

    costs_2gpu = calc.candidate_costs(Job(1, 0.0, 2, 4, 8, 3.0), model, snapshot)
    costs_1gpu = calc.candidate_costs(Job(2, 0.0, 1, 4, 8, 3.0), model, snapshot)

    assert costs_2gpu[(0, 1)][0] == pytest.approx(2 / 3)
    assert costs_1gpu[(0, 0)][0] == pytest.approx(-1 / 3)
    for costs in (costs_2gpu, costs_1gpu):
        assert all(math.isfinite(value) for row in costs.values() for value in row)
    assert calc.p == pytest.approx((0.24, 0.19, 0.57))
    assert model.nodes_free() == resources_before


# TST08: Lấp GPU của toàn bộ cluster 0, giữ các cluster khác trống.
# Cluster 0 phải có cost mặc định, cờ 0 và histogram dồn vào ô 0 GPU.
def test_tst08_sentinel_cluster_without_eligible():
    env = EnvironmentConfig()
    calc = CostFeatureCalculator(env, FragmentationConfig())
    model = ResourceModel(env)
    for n in range(env.nodes_per_cluster):
        model.allocate(Job(n, 0.0, 4, 4, 8, 3.0), 0, n)

    job = Job(10, 0.0, 2, 4, 8, 3.0)
    snapshot = calc.snapshot_p_tilde([])
    costs = calc.candidate_costs(job, model, snapshot)
    stats = calc.cluster_stats(model, job, snapshot, costs)

    assert calc.cluster_best_cost(costs, 0) == (C_STAR_SENTINEL, False)
    assert stats[0] == pytest.approx([1, 0, 0, 0, 0, 1, 0, 0, C_STAR_SENTINEL, 0])
    assert stats[1][-3] == 1.0
    assert stats[1][-1] == 1.0


# QD3: Tạo một node thiếu CPU, một node thiếu RAM và một node thiếu GPU.
# Chỉ node đủ cả ba có cost. Tỷ lệ blocking là None khi không node nào đủ GPU.
def test_qd3_blocking_counts_logged_not_masked():
    env = EnvironmentConfig(num_clusters=2, nodes_per_cluster=2)
    calc = CostFeatureCalculator(env, FragmentationConfig())
    model = ResourceModel(env)
    model.allocate(Job(0, 0.0, 1, 14, 8, 3.0), 0, 0)
    model.allocate(Job(1, 0.0, 1, 4, 60, 3.0), 0, 1)
    model.allocate(Job(2, 0.0, 4, 4, 8, 3.0), 1, 0)

    job = Job(3, 0.0, 2, 4, 8, 3.0)
    eligibility_before = model.eligible_nodes(job)
    assert calc.blocking(model, job) == (3, 2, pytest.approx(2 / 3))
    assert model.eligible_nodes(job) == eligibility_before == [[False, False], [False, True]]
    assert set(calc.candidate_costs(job, model, calc.p)) == {(1, 1)}

    model.allocate(Job(4, 0.0, 1, 4, 8, 3.0), 1, 1)
    job_4gpu = Job(5, 0.0, 4, 4, 8, 3.0)
    assert calc.blocking(model, job_4gpu) == (0, 0, None)