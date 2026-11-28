"""Cum 1. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 1 - T1.1 - TST01: chua lam")
def test_tst01_resource_conservation():
    """TST01: free + allocated == capacity sau moi allocate/release; khong am, khong vuot; allocate that bai KHONG doi state"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 1 - T1.1 - TST02: chua lam")
def test_tst02_one_job_one_node():
    """TST02: Mot job chi tren MOT node; allocate trung / release 2 lan => ValueError"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 1 - T1.1 - TST11-unit: chua lam")
def test_tst11_unit_can_ever_fit_injected_job():
    """TST11-unit: Job tiem thu cong (vd 4 GPU + 32 CPU) => can_ever_fit False"""
    raise NotImplementedError
