"""Cum 5. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 5 - T5.1 - D1: chua lam")
def test_d1_l_scale_reproducible_train_only():
    """D1: Cung train workload + seed => cung l_scale; origin = calibrated_random_valid; khong mau => loi"""
    raise NotImplementedError
