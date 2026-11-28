"""Cum 4. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 4 - T4.1 - D2: chua lam")
def test_d2_best_fit_tie_break():
    """D2: Best Fit hoa => (cluster_id, node_id) nho nhat"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 4 - T4.1 - D2: chua lam")
def test_d2_rr_pointer_only_on_select():
    """D2: Con tro RR chi cap nhat o SELECT_CLUSTER"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 4 - T4.1 - TST16: chua lam")
def test_tst16_same_queue_gate_workload():
    """TST16: 5 scheduler dung chung workload, Gate, queue, Execution Manager; simulator rieng moi scheduler"""
    raise NotImplementedError
