"""Cum 3. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 3 - T3.4 - TST13: chua lam")
def test_tst13_one_management_many_cluster_transitions():
    """TST13: Management->FWD->ALLOCATE->Management ke: 1 M + 2 C transition, reward dung; Gate-only 0"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.4 - TST14: chua lam")
def test_tst14_mixed_discount_nstep():
    """TST14: gamma=1 trong job, gamma_global giua job; terminal => bootstrap 0; batch boundary khong phai terminal"""
    raise NotImplementedError
