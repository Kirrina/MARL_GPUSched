"""Cum 0. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 0 - T0.4 - IC0: chua lam")
def test_ic0_fake_event_log_valid():
    """IC0: Records sap theo thoi gian, roundtrip EventLogWriter/read_event_log, co ban ghi ratio=None khi n_g=0"""
    raise NotImplementedError
