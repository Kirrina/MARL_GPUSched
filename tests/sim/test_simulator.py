"""Cum 3. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 3 - T3.2 - TST03: chua lam")
def test_tst03_gate_only_no_decision():
    """TST03: Global ineligible: 0 DecisionPoint, 0 transition, dung queue lifecycle"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.2 - TST12: chua lam")
def test_tst12_release_exact_time_integration():
    """TST12: Release dung t_alloc + duration; COMPLETE -> ARRIVAL -> mot sweep"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.2 - EPISODE: chua lam")
def test_episode_full_episode_to_terminal():
    """EPISODE: FirstFit chay het workload synthetic toi Terminal; Event Log du loai event; invariants giu"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.3 - TST21: chua lam")
def test_tst21_clone_contract():
    """TST21: contracts.clone_check.check_clone_contract(EventSimulator, FirstFit, jobs) == []"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 3 - T3.3 - TST22: chua lam")
def test_tst22_clone_shadow_no_log():
    """TST22: Ban clone is_shadow=True, khong ghi Event Log, khong doi bo dem episode"""
    raise NotImplementedError
