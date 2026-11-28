"""Cum 5. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 5 - T5.4 - TST20: chua lam")
def test_tst20_checkpoint_roundtrip_argmax():
    """TST20: Nap checkpoint => argmax giong het; giu optimizer state; best chi theo validation"""
    raise NotImplementedError
