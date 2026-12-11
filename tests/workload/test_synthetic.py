import pytest

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.validators import check_workload_jobs
from gpusched.contracts.workload_file import load_workload, save_workload
from gpusched.workload import cpu_ram
from gpusched.workload.synthetic import generate_synthetic

# W06: Sinh 10.000 job ở mức tải GPU mục tiêu 65%.
# Tốc độ job đến phải đúng công thức và tải đo được sai lệch tối đa 5% tương đối.
def test_w06_offered_load_rate():
    cfg = ExperimentConfig()
    target_load = 0.65
    header, jobs = generate_synthetic(
        cfg, n_jobs=10_000, offered_load=target_load, seed=0, workload_id="w06",
    )

    expected_rate = target_load * cfg.env.total_gpus / 7.0
    assert header.generator_params["lambda"] == pytest.approx(expected_rate)

    gpu_seconds = sum(job.gpu_req * job.duration for job in jobs)
    measured_load = gpu_seconds / (jobs[-1].arrival_time * cfg.env.total_gpus)
    assert measured_load == pytest.approx(target_load, rel=0.05)

# D3: CPU và RAM phải thuộc các tập giá trị trong config.
# Khi chỉ đổi seed CPU, nhu cầu CPU phải đổi, còn RAM, GPU và thời điểm đến giữ nguyên.
def test_d3_cpu_ram_discrete_independent(monkeypatch):
    cfg = ExperimentConfig()
    params = dict(n_jobs=64, offered_load=0.65, seed=0, workload_id="d3")
    _, jobs = generate_synthetic(cfg, **params)

    assert all(job.cpu_req in cfg.workload.cpu_choices for job in jobs)
    assert all(job.ram_req in cfg.workload.ram_gib_choices for job in jobs)

    original_make_rng = cpu_ram.make_rng

    def make_rng_with_different_cpu_seed(seed, label):
        if label == "cpu":
            seed += 1
        return original_make_rng(seed, label)

    monkeypatch.setattr(cpu_ram, "make_rng", make_rng_with_different_cpu_seed)
    _, changed_jobs = generate_synthetic(cfg, **params)

    assert [j.cpu_req for j in changed_jobs] != [j.cpu_req for j in jobs]
    assert [j.ram_req for j in changed_jobs] == [j.ram_req for j in jobs]
    assert [j.gpu_req for j in changed_jobs] == [j.gpu_req for j in jobs]
    assert [j.arrival_time for j in changed_jobs] == [j.arrival_time for j in jobs]

# TST18-syn: Sinh và lưu hai workload với cùng config và seed.
# Hai file phải giống nhau từng byte, có cùng hash và dữ liệu đọc lại phải hợp lệ theo C1.
def test_tst18_syn_reproducible_hash(tmp_path):
    cfg = ExperimentConfig()
    params = dict(n_jobs=20, offered_load=0.65, seed=0, workload_id="syn_065_s0")
    header, jobs = generate_synthetic(cfg, **params)
    other_header, other_jobs = generate_synthetic(cfg, **params)

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    save_workload(first_path, header, jobs)
    save_workload(second_path, other_header, other_jobs)

    saved_header, saved_jobs = load_workload(first_path)
    assert saved_header.content_hash
    assert saved_header.content_hash == other_header.content_hash
    assert first_path.read_bytes() == second_path.read_bytes()
    assert saved_jobs == jobs
    assert [job.job_id for job in saved_jobs] == list(range(20))
    assert all(job.duration == 3.0 for job in saved_jobs)
    assert all(job.source_label == "synthetic" for job in saved_jobs)
    assert check_workload_jobs(saved_jobs, cfg.env, cfg.workload) == []