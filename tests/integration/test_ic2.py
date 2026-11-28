"""Cum 5. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 5 - T5.3 - IC2: chua lam")
def test_ic2_one_episode_end_to_end():
    """IC2: Trainer + EventSimulator that chay 1 episode; TST13/14/16 xanh; require_ready_for_training duoc goi"""
    raise NotImplementedError
