"""Cum 6. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 6 - T6.1 - TST18: chua lam")
def test_tst18_philly_filter_no_clamp():
    """TST18: Giu {1,2,4}, single-node, timestamp hop le; khong clamp; duration giu nguyen; filter_stats; synthetic_fill co nhan"""
    raise NotImplementedError
