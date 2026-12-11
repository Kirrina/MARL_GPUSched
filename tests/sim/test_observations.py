import json
from dataclasses import replace
from pathlib import Path

import pytest

from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.env_schema import Job
from gpusched.contracts.examples import example_cluster_decision, example_management_decision
from gpusched.contracts.validators import check_decision_point
from gpusched.sim.cost import CostFeatureCalculator
from gpusched.sim.models import ResourceModel
from gpusched.sim.observations import ObservationBuilder


GOLDEN = Path(__file__).resolve().parents[1] / "contracts" / "golden"


def _load_golden(name):
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def _set_gpu_free(model, cluster, free_gpus):
    for n, free in enumerate(free_gpus):
        used = model.env.gpu_per_node - free
        if used:
            model.allocate(Job(n + 1, 0.0, used, 1, 4, 3.0), cluster, n)


def _management_with_gpu_usage(fixture):
    env, frag = EnvironmentConfig(), FragmentationConfig()
    model, cost = ResourceModel(env), CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)
    _set_gpu_free(model, fixture["cluster"], fixture["gpu_free"])

    demand = fixture["job"]
    job = Job(0, 0.0, demand["gpu"], demand["cpu"], demand["ram"], 3.0)
    p_tilde = cost.snapshot_p_tilde([])
    return builder.build_management(
        model, job, p_tilde, cost.candidate_costs(job, model, p_tilde),
        episode_id=0, attempt_id=0, sim_time=0.0,
    )


# TST04: Cluster 0 và 2 đã đầy, cluster 1 còn chỗ.
# Management được chọn cả ba. Nếu chọn cluster 0, chỉ có thể Forward tới 1.
def test_tst04_management_mask_all_true():
    env, frag = EnvironmentConfig(), FragmentationConfig()
    model, cost = ResourceModel(env), CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)

    for k in (0, 2):
        for n in range(env.nodes_per_cluster):
            running = Job(1 + k * env.nodes_per_cluster + n, 0.0, 4, 4, 8, 3.0)
            model.allocate(running, k, n)

    job = Job(0, 0.0, 2, 4, 16, 3.0)
    p_tilde = cost.snapshot_p_tilde([])
    cands = cost.candidate_costs(job, model, p_tilde)
    ids = dict(episode_id=0, attempt_id=0, sim_time=0.0)

    management = builder.build_management(model, job, p_tilde, cands, **ids)
    assert check_decision_point(management, env, frag) == []
    assert management.management_mask == [True, True, True]
    assert management.eligible_nodes[0] == [False] * env.nodes_per_cluster

    cluster = builder.build_cluster(
        model, job, p_tilde, cands,
        current=0, visited=[True, False, False], forward_count=0, **ids,
    )
    assert check_decision_point(cluster, env, frag) == []
    assert cluster.alloc_mask == [False] * env.nodes_per_cluster
    assert cluster.alloc_delta_f == [0.0] * env.nodes_per_cluster
    assert cluster.forward_mask == [False, True, False]


# GOLDEN: Hệ thống trống với job 2 GPU, 4 CPU, 16 GiB RAM.
# So sánh với s01 và kiểm tra quan sát ở 0, 1, 2 lần Forward.
def test_golden_matches_examples_and_golden():
    fixture = _load_golden("s01_empty_system_job2gpu.json")
    expected = fixture["expected"]
    demand = fixture["job"]

    env, frag = EnvironmentConfig(), FragmentationConfig()
    model, cost = ResourceModel(env), CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)
    job = Job(0, 0.0, demand["gpu"], demand["cpu"], demand["ram"], 3.0)
    p_tilde = cost.snapshot_p_tilde([])
    cands = cost.candidate_costs(job, model, p_tilde)
    ids = dict(episode_id=0, attempt_id=0, sim_time=0.0)

    management = builder.build_management(model, job, p_tilde, cands, **ids)
    assert management == example_management_decision(env, frag)
    assert management.job_features == pytest.approx(expected["job_features"])
    for row in management.node_features:
        for node in row:
            assert node == pytest.approx(expected["node_features_each"])
    for row in management.cluster_stats:
        assert row == pytest.approx(expected["cluster_stats_each"])

    for count in range(env.num_clusters):
        visited = [k <= count for k in range(env.num_clusters)]
        cluster = builder.build_cluster(
            model, job, p_tilde, cands,
            current=count, visited=visited, forward_count=count, **ids,
        )
        assert cluster == example_cluster_decision(
            env, frag, current_cluster=count, forward_count=count,
        )
        assert cluster.alloc_delta_f == pytest.approx(
            [expected["delta_f_hat"]] * env.nodes_per_cluster,
        )


# F2 đối chiếu histogram, tải và phân mảnh của cluster đã cấp phát GPU.
def test_golden_fragmented_cluster_observation():
    fixture = _load_golden("f2_fragmented_cluster.json")
    expected = fixture["expected"]
    decision = _management_with_gpu_usage(fixture)
    row = decision.cluster_stats[fixture["cluster"]]

    assert row[:-3] == pytest.approx(expected["histogram"] + [expected["u"], expected["F_norm"]])


# F3 đối chiếu hàng cluster_stats và eligibility khi tất cả node trong cluster đều kín GPU.
def test_golden_ineligible_cluster_observation():
    fixture = _load_golden("f3_ineligible_cluster.json")
    expected = fixture["expected"]
    decision = _management_with_gpu_usage(fixture)
    cluster = fixture["cluster"]

    assert decision.eligible_nodes[cluster] == expected["eligible_nodes"]
    assert decision.cluster_stats[cluster] == expected["cluster_stats"]


# F4 đối chiếu vị trí, lịch sử và hai mask sau lần Forward thứ hai.
def test_golden_second_forward_observation():
    fixture = _load_golden("f4_second_forward.json")
    path, demand = fixture["forward_path"], fixture["job"]
    env, frag = EnvironmentConfig(), FragmentationConfig()
    model, cost = ResourceModel(env), CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)
    job = Job(0, 0.0, demand["gpu"], demand["cpu"], demand["ram"], 3.0)
    p_tilde = cost.snapshot_p_tilde([])

    decision = builder.build_cluster(
        model, job, p_tilde, cost.candidate_costs(job, model, p_tilde),
        current=path[-1], visited=[k in path for k in range(env.num_clusters)], forward_count=len(path) - 1,
        episode_id=0, attempt_id=0, sim_time=0.0,
    )
    for name, value in fixture["expected"].items():
        assert getattr(decision, name) == value


# F5 kiểm tra DecisionPoint nhận đúng phân bố EMA trong lượt có queue rỗng.
def test_golden_empty_queue_observation():
    fixture = _load_golden("f5_empty_queue.json")
    env = EnvironmentConfig()
    frag = replace(FragmentationConfig(), p_init=tuple(fixture["p"]))
    model, cost = ResourceModel(env), CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)
    job = Job(0, 0.0, 2, 4, 16, 3.0)
    p_tilde = cost.snapshot_p_tilde(fixture["queue_gpu_reqs"])

    decision = builder.build_management(
        model, job, p_tilde, cost.candidate_costs(job, model, p_tilde),
        episode_id=0, attempt_id=0, sim_time=0.0,
    )
    assert decision.p_tilde == fixture["expected"]["p_tilde"]


# F6 đối chiếu alloc_delta_f ở node xét cấp phát trong cả ba kịch bản phân mảnh.
def test_golden_skewed_fragmentation_observation():
    fixture = _load_golden("f6_skewed_fragmentation.json")
    env, frag = EnvironmentConfig(), FragmentationConfig()
    cost = CostFeatureCalculator(env, frag)
    builder = ObservationBuilder(env, frag, cost)
    p_tilde = fixture["p_tilde"]

    for case, normalized in zip(fixture["placements"], fixture["expected"]["delta_f_hat"], strict=True):
        model = ResourceModel(env)
        _set_gpu_free(model, 0, [case["free_before"]])
        job = Job(0, 0.0, case["gpu_req"], 4, 16, 3.0)
        decision = builder.build_cluster(
            model, job, p_tilde, cost.candidate_costs(job, model, p_tilde),
            current=0, visited=[True, False, False], forward_count=0,
            episode_id=0, attempt_id=0, sim_time=0.0,
        )
        assert decision.alloc_mask[0]
        assert decision.alloc_delta_f[0] == pytest.approx(normalized)
