import pytest

from gpusched.contracts.config import EnvironmentConfig
from gpusched.contracts.env_schema import Job
from gpusched.sim.models import ResourceModel

# TST01 — Cấp (2 GPU, 4 CPU, 8 GiB), 
# kiểm tra node còn (2, 12, 56), rồi trả về (4, 16, 64). 
# Thử thêm một lần cấp thất bại và kiểm tra tài nguyên giữ nguyên.
def test_tst01_resource_conservation():
    model = ResourceModel(EnvironmentConfig())
    job = Job(1, 0.0, 2, 4, 8, 3.0)

    empty = model.nodes_free()
    assert empty == [(4, 16, 64)] * 12
    model.check_invariants()

    model.allocate(job, 0, 0)
    expected = [(2, 12, 56), *empty[1:]]
    assert model.nodes_free() == expected
    model.check_invariants()

    # Mỗi job dưới đây thiếu đúng một loại tài nguyên ở node (0, 0).
    blocked_jobs = [
        Job(2, 0.0, 4, 1, 4, 3.0),
        Job(3, 0.0, 1, 16, 4, 3.0),
        Job(4, 0.0, 1, 1, 64, 3.0),
    ]
    for blocked in blocked_jobs:
        with pytest.raises(ValueError):
            model.allocate(blocked, 0, 0)
        assert model.nodes_free() == expected
        model.check_invariants()

    assert model.release(job.job_id) == (0, 0)
    assert model.nodes_free() == empty
    model.check_invariants()

#TST02 — Cấp cùng job sang node thứ hai. Trả tài nguyên lần hai.
def test_tst02_one_job_one_node():
    model = ResourceModel(EnvironmentConfig())
    job = Job(1, 0.0, 2, 4, 8, 3.0)
    model.allocate(job, 0, 0)
    before = model.nodes_free()

    with pytest.raises(ValueError):
        model.allocate(job, 1, 0)

    assert model.location(job.job_id) == (0, 0)
    assert model.nodes_free() == before

    model.release(job.job_id)
    after_release = model.nodes_free()

    with pytest.raises(ValueError):
        model.release(job.job_id)

    assert model.nodes_free() == after_release
    model.check_invariants()

#TST11 đơn vị — Job cần 32 CPU phải có can_ever_fit() == False trên hệ thống có 16 CPU mỗi node
def test_tst11_unit_can_ever_fit_injected_job():
    model = ResourceModel(EnvironmentConfig())
    fits_exactly = Job(1, 0.0, 4, 16, 64, 3.0)
    too_large = Job(2, 0.0, 4, 32, 64, 3.0)

    assert model.can_ever_fit(fits_exactly) is True
    assert model.can_ever_fit(too_large) is False