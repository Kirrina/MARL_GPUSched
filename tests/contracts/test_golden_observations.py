"""Đối chiếu sáu golden F1–F6 với công thức và hợp đồng C2."""
import json
from pathlib import Path

import pytest

from gpusched.contracts import formulas
from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.decision import C_STAR_SENTINEL
from gpusched.contracts.examples import example_cluster_decision, example_management_decision
from gpusched.contracts.validators import check_decision_point


ENV = EnvironmentConfig()
FRAG = FragmentationConfig()
GOLDEN = Path(__file__).parent / "golden"


def _load(name):
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def _management_with_gpu_usage(fixture):
    job = fixture["job"]
    dp = example_management_decision(ENV, FRAG, **job)
    free_by_cluster = [[ENV.gpu_per_node] * ENV.nodes_per_cluster for _ in dp.cluster_stats]
    free_by_cluster[fixture["cluster"]] = fixture["gpu_free"]
    utilization = [1.0 - sum(free) / ENV.cluster_gpus for free in free_by_cluster]

    for k, free in enumerate(free_by_cluster):
        eligible = [gpu >= job["gpu"] for gpu in free]
        dp.eligible_nodes[k] = eligible
        for n, gpu in enumerate(free):
            if gpu < ENV.gpu_per_node:
                dp.node_features[k][n] = [
                    gpu / ENV.gpu_per_node,
                    1.0 - 1 / ENV.cpu_per_node,
                    1.0 - 4 / ENV.ram_gib_per_node,
                    1 / ENV.gpu_per_node,
                ]
        histogram = formulas.gpu_histogram(free, ENV.gpu_per_node)
        f_norm = formulas.cluster_fragmentation_norm(
            free, dp.p_tilde, FRAG.gpu_demands, ENV.gpu_per_node, FRAG.epsilon_f,
        )
        dl = formulas.delta_l(utilization, k, job["gpu"], ENV.cluster_gpus)
        dl_hat = formulas.delta_l_hat(dl, FRAG.l_scale, FRAG.epsilon_l)
        costs = [
            formulas.placement_cost(
                formulas.delta_f_hat(gpu, job["gpu"], dp.p_tilde, FRAG.gpu_demands,
                                     ENV.gpu_per_node, FRAG.epsilon_f),
                dl_hat, FRAG.w,
            )
            for gpu, fits in zip(free, eligible) if fits
        ]
        dp.cluster_stats[k] = [h / ENV.nodes_per_cluster for h in histogram] + [
            utilization[k], f_norm, sum(eligible) / ENV.nodes_per_cluster,
            min(costs, default=C_STAR_SENTINEL), float(bool(costs)),
        ]
    assert check_decision_point(dp, ENV, FRAG) == []
    return dp


# F1 dùng hệ thống trống và đối chiếu các đặc trưng cùng C*.
def test_golden_f1_empty_system():
    fixture = _load("s01_empty_system_job2gpu.json")
    expected = fixture["expected"]
    dp = example_management_decision(ENV, FRAG, **fixture["job"])

    assert check_decision_point(dp, ENV, FRAG) == []
    assert dp.job_features == pytest.approx(expected["job_features"])
    assert all(node == expected["node_features_each"] for row in dp.node_features for node in row)
    for stats in dp.cluster_stats:
        assert stats == pytest.approx(expected["cluster_stats_each"])


# F2 đối chiếu histogram chuẩn hóa, mức tải, phân mảnh và B4 của một cluster.
def test_golden_f2_fragmented_cluster():
    fixture = _load("f2_fragmented_cluster.json")
    expected = fixture["expected"]
    dp = _management_with_gpu_usage(fixture)
    stats = dp.cluster_stats[fixture["cluster"]]

    assert stats[:-3] == pytest.approx(expected["histogram"] + [expected["u"], expected["F_norm"]])
    assert formulas.b4(fixture["gpu_free"], ENV.gpu_per_node, FRAG.epsilon_f) == pytest.approx(expected["B4"])


# F3 dùng cluster kín GPU để đối chiếu sentinel và các cờ hợp lệ bằng 0.
def test_golden_f3_ineligible_cluster():
    fixture = _load("f3_ineligible_cluster.json")
    expected = fixture["expected"]
    dp = _management_with_gpu_usage(fixture)
    cluster = fixture["cluster"]

    assert dp.eligible_nodes[cluster] == expected["eligible_nodes"]
    assert dp.cluster_stats[cluster] == expected["cluster_stats"]


# F4 đối chiếu quan sát sau lần Forward thứ hai trong hệ thống trống.
def test_golden_f4_second_forward():
    fixture = _load("f4_second_forward.json")
    expected = fixture["expected"]
    path = fixture["forward_path"]
    dp = example_cluster_decision(
        ENV, FRAG, current_cluster=path[-1], forward_count=len(path) - 1, **fixture["job"],
    )

    assert check_decision_point(dp, ENV, FRAG) == []
    for name, value in expected.items():
        assert getattr(dp, name) == value


# F5 giữ nguyên EMA lệch khi danh sách job đang chờ rỗng.
def test_golden_f5_empty_queue():
    fixture = _load("f5_empty_queue.json")
    pq = formulas.queue_distribution(fixture["queue_gpu_reqs"], FRAG.gpu_demands)
    p_tilde = formulas.mix_distribution(fixture["p"], pq, FRAG.lambda_queue)

    assert pq is None
    assert p_tilde == tuple(fixture["expected"]["p_tilde"])


# F6 đối chiếu bảng phân mảnh và ba ca cấp phát dưới phân bố nhu cầu lệch.
def test_golden_f6_skewed_fragmentation():
    fixture = _load("f6_skewed_fragmentation.json")
    expected = fixture["expected"]
    p_tilde = fixture["p_tilde"]
    gpus = ENV.gpu_per_node

    assert [formulas.fragmentation(r, p_tilde, FRAG.gpu_demands) for r in range(gpus + 1)] == pytest.approx(expected["F"])
    assert formulas.fragmentation_max(p_tilde, FRAG.gpu_demands, gpus) == pytest.approx(expected["F_max"])
    for case, delta, normalized in zip(fixture["placements"], expected["delta_f"], expected["delta_f_hat"], strict=True):
        args = (case["free_before"], case["gpu_req"], p_tilde, FRAG.gpu_demands)
        assert formulas.delta_f(*args) == pytest.approx(delta)
        assert formulas.delta_f_hat(*args, gpus, FRAG.epsilon_f) == pytest.approx(normalized)
