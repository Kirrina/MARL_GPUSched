import json
from pathlib import Path
import pytest
from gpusched.contracts import formulas as fm
from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.examples import example_cluster_decision, example_management_decision
from gpusched.contracts.validators import check_action, check_decision_point
from gpusched.contracts.decision import SchedulingAction

G = json.loads((Path(__file__).parent / "golden" / "s01_empty_system_job2gpu.json").read_text())["expected"]
ENV, FRAG = EnvironmentConfig(), FragmentationConfig()
P, D = FRAG.p_init, FRAG.gpu_demands


def test_fragmentation_table():
    assert [round(fm.fragmentation(r, P, D), 6) for r in range(5)] == [0, 0.666667, 0.666667, 1.0, 0]
    assert fm.fragmentation_max(P, D, 4) == pytest.approx(G["f_max"])


def test_delta_f_hat_and_cost():
    assert fm.delta_f_hat(4, 2, P, D, 4, 1e-8) == pytest.approx(G["delta_f_hat"], abs=1e-9)
    dl = fm.delta_l([0, 0, 0], 0, 2, ENV.cluster_gpus)
    assert dl == pytest.approx(G["delta_l"], abs=1e-9)
    c = fm.placement_cost(G["delta_f_hat"], fm.delta_l_hat(dl, 1.0, 1e-8), 0.2)
    assert c == pytest.approx(G["c_star"], abs=1e-8)


def test_examples_match_golden_and_validate():
    m = example_management_decision(ENV, FRAG)
    assert check_decision_point(m, ENV, FRAG) == []
    assert m.job_features == pytest.approx(G["job_features"])
    for row in m.cluster_stats:
        assert row == pytest.approx(G["cluster_stats_each"], abs=1e-8)
    c = example_cluster_decision(ENV, FRAG, current_cluster=1, forward_count=1)
    assert check_decision_point(c, ENV, FRAG) == []
    # forward_count=1 tai cluster 1 => da tham {0, 1}; chi con Forward toi 2 (MASK03)
    assert c.q_j == 0.5 and c.visited_flags == [1.0, 1.0, 0.0]
    assert c.forward_mask == [False, False, True]
    assert check_action(c, SchedulingAction.forward(1)) != []      # ve chinh minh
    assert check_action(c, SchedulingAction.forward(0)) != []      # ve cluster da tham
    assert check_action(c, SchedulingAction.forward(2)) == []
    assert check_action(m, SchedulingAction.allocate(0)) != []


def test_ema_and_queue_mix():
    p = fm.ema_update(P, 4, D, 0.05)
    assert sum(p) == pytest.approx(1.0) and p[2] > p[0]
    assert fm.queue_distribution([], D) is None
    pq = fm.queue_distribution([1, 1, 4, 4], D)
    assert pq == (0.5, 0.0, 0.5)
    mixed = fm.mix_distribution(P, pq, 1.0)
    assert sum(mixed) == pytest.approx(1.0)
    assert fm.mix_distribution(P, None, 1.0) == tuple(P)


def test_b4_and_cpu_ram_blocked():
    assert fm.b4([4, 2, 2, 0], 4, 1e-8) == pytest.approx(4 / 8)
    # Quyet dinh 3: 3 node du GPU, 2 bi chan boi CPU/RAM -> 2/3 ; khong node du GPU -> N/A
    nodes = [(4, 16, 64), (4, 2, 64), (2, 16, 64), (3, 16, 8)]
    n_g, n_b, ratio = fm.cpu_ram_blocked(nodes, gpu_req=3, cpu_req=4, ram_req=16)
    assert (n_g, n_b) == (3, 2) and ratio == pytest.approx(2 / 3)
    assert fm.cpu_ram_blocked([(1, 16, 64)], 4, 1, 1) == (0, 0, None)
