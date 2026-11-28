"""Contract 1.1.0: sentinel, validator MASK02/03/visited, percentile, chot chan calibration + he so reward,
va cac vi du tinh tay trong Cam nang dong doi V1 (F2, F5, F6, Phu luc B.2). Chi kiem MUC CONG THUC/HOP DONG;
golden muc observation F1-F6 la task T0.2 (Cum 0)."""
import copy

import pytest

from gpusched.contracts import formulas as fm
from gpusched.contracts.config import (EnvironmentConfig, ExperimentConfig, FragmentationConfig,
                                       RewardConfig)
from gpusched.contracts.decision import C_STAR_SENTINEL, PlacementResult
from gpusched.contracts.enums import ActionType, PlacementStatus
from gpusched.contracts.examples import example_cluster_decision, example_management_decision
from gpusched.contracts.validators import check_decision_point
from gpusched.contracts.version import CONTRACT_VERSION

ENV, FRAG = EnvironmentConfig(), FragmentationConfig()
D = FRAG.gpu_demands


def test_version_and_sentinel_follow_spec_f13():
    assert CONTRACT_VERSION == "1.1.0"
    assert C_STAR_SENTINEL == 0.0


def test_placement_result_carries_job_and_attempt_id():
    r = PlacementResult(PlacementStatus.OK, ActionType.ALLOCATE, job_id=17, attempt_id=3)
    assert (r.job_id, r.attempt_id) == (17, 3)


# ---------- Cam nang F2: free GPU [4,2,2,0] ----------
def test_guide_f2_histogram_and_b4():
    assert fm.gpu_histogram([4, 2, 2, 0], 4) == [1, 0, 2, 0, 1]
    assert fm.b4([4, 2, 2, 0], 4, 1e-8) == pytest.approx(0.5)


# ---------- Cam nang F6 / A4: dau cua dF theo p_tilde ----------
def test_guide_f6_delta_f_signs_p_02_03_05():
    p = (0.2, 0.3, 0.5)
    assert [fm.fragmentation(r, p, D) for r in range(5)] == pytest.approx([0, 0.8, 1.0, 1.5, 0])
    assert fm.delta_f(4, 1, p, D) == pytest.approx(+1.5)     # 1 GPU vao node trong
    assert fm.delta_f(2, 2, p, D) == pytest.approx(-1.0)     # 2 GPU vao node con 2
    assert fm.delta_f(4, 4, p, D) == pytest.approx(0.0)      # 4 GPU vao node trong: dF = 0


def test_guide_appendix_b2_delta_f_hat_and_cost():
    p = (0.1, 0.1, 0.8)
    assert fm.fragmentation_max(p, D, 4) == pytest.approx(2.4)
    assert fm.delta_f_hat(4, 2, p, D, 4, 1e-8) == pytest.approx(2 / 3)
    assert fm.delta_f_hat(3, 1, p, D, 4, 1e-8) == pytest.approx(-1 / 3)
    assert fm.delta_f_hat(4, 4, p, D, 4, 1e-8) == pytest.approx(0.0)
    assert fm.placement_cost(2 / 3, -0.1, 0.2) == pytest.approx(0.51333333, abs=1e-6)


def test_guide_f5_empty_queue_p_tilde_equals_p():
    p = (0.2, 0.3, 0.5)
    assert fm.mix_distribution(p, fm.queue_distribution([], D), 1.0) == p


# ---------- Percentile dung chung ----------
def test_percentile_nearest_rank():
    assert fm.percentile_nearest_rank([4, 1, 3, 2], 0.95) == 4
    assert fm.percentile_nearest_rank([4, 1, 3, 2], 0.5) == 2
    assert fm.percentile_nearest_rank(range(1, 101), 0.95) == 95
    with pytest.raises(ValueError):
        fm.percentile_nearest_rank([], 0.95)
    with pytest.raises(ValueError):
        fm.percentile_nearest_rank([1.0], 0.0)


# ---------- Chot chan truoc training that ----------
CALIBRATED = FragmentationConfig(l_scale=0.01, l_scale_origin="calibrated_random_valid")


def test_require_calibrated_blocks_placeholder():
    with pytest.raises(RuntimeError, match="l_scale"):
        ExperimentConfig(reward=RewardConfig(values_signed_off=True)).require_ready_for_training()
    ExperimentConfig(frag=CALIBRATED, reward=RewardConfig(values_signed_off=True)).require_ready_for_training()
    with pytest.raises(ValueError):
        FragmentationConfig(l_scale_origin="tu_dat").validate()


# ---------- Validator: cac loi truoc day lot qua ----------
def _cluster_dp():
    return example_cluster_decision(ENV, FRAG, current_cluster=1, forward_count=1)


def test_valid_examples_pass_for_all_forward_counts():
    for c in range(ENV.num_clusters):
        for m in range(ENV.forward_count_max + 1):
            dp = example_cluster_decision(ENV, FRAG, current_cluster=c, forward_count=m)
            assert check_decision_point(dp, ENV, FRAG) == [], (c, m)
            assert sum(dp.visited_flags) == m + 1
    with pytest.raises(ValueError):
        example_cluster_decision(ENV, FRAG, forward_count=ENV.num_clusters)


def test_validator_rejects_forward_to_visited_cluster():
    dp = _cluster_dp()
    dp.forward_mask = [True, False, True]          # cluster 0 da tham
    assert any("MASK03" in e for e in check_decision_point(dp, ENV, FRAG))


def test_validator_rejects_visited_inconsistent_with_q():
    dp = _cluster_dp()
    dp.visited_flags = [0.0, 1.0, 0.0]             # q_j=0.5 => phai co 2 cluster da tham
    assert any("visited_flags" in e for e in check_decision_point(dp, ENV, FRAG))


def test_validator_rejects_alloc_mask_not_matching_eligibility():
    dp = _cluster_dp()
    dp.eligible_nodes = copy.deepcopy(dp.eligible_nodes)
    dp.eligible_nodes[1][0] = False                # node 0 khong hop le nhung alloc_mask van True
    errs = check_decision_point(dp, ENV, FRAG)
    assert any("MASK02" in e for e in errs)


def test_validator_rejects_forward_to_cluster_without_eligible_node():
    dp = example_cluster_decision(ENV, FRAG, current_cluster=0, forward_count=0)
    M = ENV.nodes_per_cluster
    dp.eligible_nodes[2] = [False] * M
    dp.cluster_stats[2][-3:] = [0.0, C_STAR_SENTINEL, 0.0]
    assert any("MASK03" in e for e in check_decision_point(dp, ENV, FRAG))
    dp.forward_mask[2] = False
    assert check_decision_point(dp, ENV, FRAG) == []


def test_tst08_sentinel_and_v_eligible_checked():
    dp = example_management_decision(ENV, FRAG)
    M = ENV.nodes_per_cluster
    dp.eligible_nodes[2] = [False] * M
    dp.cluster_stats[2][-3:] = [0.0, 1.0, 0.0]     # sentinel cu (1.0) => phai bi bat
    assert any("C_STAR_SENTINEL" in e for e in check_decision_point(dp, ENV, FRAG))
    dp.cluster_stats[2][-3:] = [0.0, C_STAR_SENTINEL, 1.0]   # v_eligible sai
    assert any("v_eligible" in e for e in check_decision_point(dp, ENV, FRAG))
    dp.cluster_stats[2][-3:] = [0.0, C_STAR_SENTINEL, 0.0]
    assert check_decision_point(dp, ENV, FRAG) == []


def test_reward_values_must_be_signed_off_before_training():
    with pytest.raises(RuntimeError, match="RewardConfig"):
        ExperimentConfig(frag=CALIBRATED).require_ready_for_training()
    assert RewardConfig().values_signed_off is False          # mac dinh: TUNE, chua ky (spec muc 8)
