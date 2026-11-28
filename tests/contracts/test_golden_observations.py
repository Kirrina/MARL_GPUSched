"""Cum 0. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 0 - T0.2 - GOLDEN: chua lam")
def test_golden_golden_f1_to_f6_hand_calculated():
    """GOLDEN: 6 fixture JSON F1-F6 (cam nang 5.1) tinh TAY o tests/contracts/golden/, ca nhom cung kiem. F1 cluster trong, F2 [4,2,2,0], F3 cluster khong eligible (C*=0, v=0), F4 Forward lan 2, F5 queue rong, F6 p_tilde lech"""
    raise NotImplementedError
