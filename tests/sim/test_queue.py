"""Cum 2. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 2 - T2.3 - TST03-unit: chua lam")
def test_tst03_unit_gate_blocks_without_rl():
    """TST03-unit: Gate False => khong tao attempt"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.3 - TST09: chua lam")
def test_tst09_one_sweep_once_per_job():
    """TST09: Moi job toi da mot lan/sweep; tail requeue dung mot lan; |Q|=1 khong defer gia"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.3 - TST10: chua lam")
def test_tst10_priority_lock():
    """TST10: defer_count >= max_defer => lock dau hang, khong requeue, khong bi vuot (cam nang B.3)"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.3 - TST11: chua lam")
def test_tst11_unschedulable_injected():
    """TST11: Job tiem khong vua node trong => UNSCHEDULABLE, khong deadlock"""
    raise NotImplementedError
