"""Cum 4. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 4 - T4.4 - IC1: chua lam")
def test_ic1_networks_forward_on_real_decisions():
    """IC1: Mang (Cum 2) forward tren DecisionPoint THAT cua EventSimulator; baseline logs doc duoc boi evaluator"""
    raise NotImplementedError
