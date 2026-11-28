"""Cum 2. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 2 - T2.1 - TST07: chua lam")
def test_tst07_p_tilde_snapshot_and_cost_signs():
    """TST07: EMA chi o arrival; queue rong p_tilde=p; snapshot dung chung truoc/sau; dau dF dung; finite"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.1 - TST08: chua lam")
def test_tst08_sentinel_cluster_without_eligible():
    """TST08: Cluster khong eligible: C*=C_STAR_SENTINEL (0), v_eligible=0"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.1 - QD3: chua lam")
def test_qd3_blocking_counts_logged_not_masked():
    """QD3: n_g/n_blocked/ratio dung; ratio None khi n_g=0; khong anh huong eligibility"""
    raise NotImplementedError
