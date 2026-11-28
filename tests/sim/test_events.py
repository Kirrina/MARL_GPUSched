"""Cum 1. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 1 - T1.2 - TST12-unit: chua lam")
def test_tst12_unit_complete_before_arrival_same_time():
    """TST12-unit: Cung timestamp: COMPLETE truoc ARRIVAL; seq tat dinh; pop_batch lay du mot timestamp"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 1 - T1.2 - TST12-unit: chua lam")
def test_tst12_unit_release_at_alloc_plus_duration():
    """TST12-unit: ExecutionManager.start tai t => COMPLETE tai t + duration; finish tra gpu_free_after dung"""
    raise NotImplementedError
