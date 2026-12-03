import pytest

from gpusched.contracts.config import RewardConfig
from gpusched.contracts.decision import PlacementResult
from gpusched.contracts.enums import ActionType, PlacementStatus
from gpusched.learning.rewards import (
    cluster_allocate_reward,
    cluster_forward_reward,
    management_reward,
    requeue_penalty,
)


# QD1: Cùng chi phí đặt job, nhưng sang cluster khác bị phạt thêm 0.1.
def test_qd1_management_reward():
    cfg = RewardConfig(lambda_m=0.1)
    result = PlacementResult(
        status=PlacementStatus.OK,
        kind=ActionType.ALLOCATE,
        initial_cluster=0,
        final_cluster=0,
        placement_cost=0.2,
    )

    assert management_reward(result, cfg) == pytest.approx(-0.2)
    result.final_cluster = 1
    assert management_reward(result, cfg) == pytest.approx(-0.3)


# QD1: Cluster đặt job thành công với cost dương hoặc âm.
# Reward phải bằng đúng giá trị đối dấu của cost.
def test_qd1_cluster_allocate_reward():
    result = PlacementResult(
        status=PlacementStatus.OK,
        kind=ActionType.ALLOCATE,
        placement_cost=0.2,
    )

    assert cluster_allocate_reward(result) == pytest.approx(-0.2)
    result.placement_cost = -0.2
    assert cluster_allocate_reward(result) == pytest.approx(0.2)


# QD1: So sánh Forward bắt buộc và chủ động ở lần 1 và lần 2.
# Với beta=0.05 và b=2, mức phạt bắt buộc là 0 rồi 0.05, chủ động là 0.05 rồi 0.10.
def test_qd1_cluster_forward_reward():
    cfg = RewardConfig(beta=0.05, b=2.0)
    result = PlacementResult(
        status=PlacementStatus.OK,
        kind=ActionType.FORWARD,
        forward_index=1,
        is_forced=True,
    )

    assert cluster_forward_reward(result, cfg) == pytest.approx(0.0)
    result.forward_index = 2
    assert cluster_forward_reward(result, cfg) == pytest.approx(-0.05)

    result.is_forced = False
    assert cluster_forward_reward(result, cfg) == pytest.approx(-0.10)
    result.forward_index = 1
    assert cluster_forward_reward(result, cfg) == pytest.approx(-0.05)


# QD1: SELECT_CLUSTER chưa phát sinh reward.
# Cả ba hàm phải báo ValueError khi nhận kết quả này.
def test_qd1_rejects_wrong_result_kind():
    cfg = RewardConfig()
    result = PlacementResult(status=PlacementStatus.OK, kind=ActionType.SELECT_CLUSTER)

    with pytest.raises(ValueError):
        management_reward(result, cfg)
    with pytest.raises(ValueError):
        cluster_allocate_reward(result)
    with pytest.raises(ValueError):
        cluster_forward_reward(result, cfg)


# QD1: Hai mức phạt khác nhau giúp kiểm tra hàm chọn đúng cấu hình
# cho Management và Cluster. Ca này chỉ gọi hàm tính phạt.
def test_qd1_requeue_penalty():
    cfg = RewardConfig(rho_m=0.5, rho=0.2)

    assert requeue_penalty(cfg, management=True) == pytest.approx(-0.5)
    assert requeue_penalty(cfg, management=False) == pytest.approx(-0.2)