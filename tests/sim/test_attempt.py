"""Cum 3. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 3 - T3.1 - TST05: chua lam")
def test_tst05_cluster_masks_and_forced_flag():
    """TST05: Allocate chi node du GPU/CPU/RAM; Forward chi cluster chua tham va co node hop le; is_forced dung"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.1 - TST06: chua lam")
def test_tst06_forward_bound_reset():
    """TST06: Khong qua K-1 Forward; visited reset moi attempt"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.1 - TST19: chua lam")
def test_tst19_requeue_dormant():
    """TST19: Duong requeue an toan khong bi kich hoat trong moi truong dong bo"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.1 - INVALID: chua lam")
def test_invalid_invalid_action_no_mutation():
    """INVALID: Action sai mask => INVALID, fingerprint/state khong doi"""
    raise NotImplementedError
