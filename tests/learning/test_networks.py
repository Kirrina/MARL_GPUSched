"""Cum 2. Bo @pytest.mark.skip va viet test THAT khi xong task tuong ung (khong doi skip thanh pass gia)."""
import pytest

@pytest.mark.skip(reason="Cum 2 - T2.4 - TST15: chua lam")
def test_tst15_four_unshared_encoders_shared_cluster_weights():
    """TST15: 4 encoder khong trung tham so; mot bo Cluster weights cho moi cluster; shape khop C2"""
    raise NotImplementedError


@pytest.mark.skip(reason="Cum 2 - T2.4 - TST15: chua lam")
def test_tst15_never_sample_invalid():
    """TST15: Sample nhieu lan khong bao gio ra action sai mask; argmax tat dinh; entropy chi tren action hop le"""
    raise NotImplementedError
