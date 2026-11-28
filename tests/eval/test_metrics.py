"""Cum 4. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 4 - T4.3 - TST17: chua lam")
def test_tst17_p_eval_independent_of_scheduler():
    """TST17: p_eval chi tu arrival C1, giong het giua scheduler; B4 khong phu thuoc EMA"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 4 - T4.3 - QD3: chua lam")
def test_qd3_pooled_blocking():
    """QD3: Pooled sum(n_blocked)/sum(n_g); N/A khi n_g=0; ty le ratio=1"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 4 - T4.3 - IC1: chua lam")
def test_ic1_fake_log_hand_calc():
    """IC1: Evaluator tren FakeEventLog (Cum 0) ra dung so tinh tay"""
    raise NotImplementedError
