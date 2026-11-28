"""Cum 2. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 2 - T2.2 - TST04: chua lam")
def test_tst04_management_mask_all_true():
    """TST04: Gate qua => management_mask [True]*K ke ca cluster khong eligible; qua check_decision_point"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.2 - GOLDEN: chua lam")
def test_golden_matches_examples_and_golden():
    """GOLDEN: Trang thai trong => trung contracts.examples (s01) va golden F1-F6"""
    raise NotImplementedError
