"""Cum 5. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 5 - T5.2 - QD2: chua lam")
def test_qd2_shadow_does_not_touch_real():
    """QD2: Fingerprint sim that + RNG truoc/sau bootstrap giong het; shadow khong sinh transition"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 5 - T5.2 - TST14: chua lam")
def test_tst14_terminal_bootstrap_zero():
    """TST14: Terminal truoc obs cua policy => bootstrap 0"""
    raise NotImplementedError
