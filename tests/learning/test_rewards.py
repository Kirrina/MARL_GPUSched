"""Cum 1. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 1 - T1.4 - QD1: chua lam")
def test_qd1_rewards_from_facts():
    """QD1: R_M, R_C^alloc, R_C^fwd forced/proactive dung vi du cam nang A.11; sai loai result => ValueError; requeue dormant"""
    raise NotImplementedError
