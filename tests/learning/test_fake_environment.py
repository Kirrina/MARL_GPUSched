"""Cum 0. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 0 - T0.3 - IC0: chua lam")
def test_ic0_fake_env_satisfies_contracts():
    """IC0: Moi DecisionPoint cua FakeEnvironment qua check_decision_point; chuoi Management->Cluster*->Allocate; check_clone_contract == []"""
    raise NotImplementedError
