"""Cum 1. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 1 - T1.3 - W06: chua lam")
def test_w06_offered_load_rate():
    """W06: lambda dat offered load muc tieu trong sai so thong ke"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 1 - T1.3 - D3: chua lam")
def test_d3_cpu_ram_discrete_independent():
    """D3: CPU/RAM thuoc tap roi rac, doc lap GPU; doi seed CPU khong doi arrivals"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 1 - T1.3 - TST18-syn: chua lam")
def test_tst18_syn_reproducible_hash():
    """TST18-syn: Cung seed => cung hash; duration = 3.0; source_label synthetic; qua check_workload_jobs"""
    raise NotImplementedError
