import pytest
from gpusched.contracts.clone_check import check_clone_contract
from gpusched.contracts.config import EnvironmentConfig, WorkloadConfig
from gpusched.contracts.enums import EventType
from gpusched.contracts.event_log import EventLogWriter, EventRecord, read_event_log
from gpusched.contracts.runner import run_episode
from gpusched.contracts.validators import check_workload_jobs
from gpusched.contracts.workload_file import JobRecord, WorkloadHeader, load_workload, save_workload
from gpusched.contracts.seeds import derive_seed, make_rng

from fake_sim import BuggySim, CounterSim, FirstFitStub

JOBS = [JobRecord(i, float(i), 1 + (i % 2), 2, 8, 3.0) for i in range(30)]


def test_workload_roundtrip_and_tamper(tmp_path):
    p = tmp_path / "w.json"
    save_workload(p, WorkloadHeader(workload_id="t", seed=1), JOBS)
    h, jobs = load_workload(p)
    assert jobs == JOBS and h.source_counts == {"synthetic": 30}
    p.write_text(p.read_text().replace('"duration": 3.0', '"duration": 4.0', 1))
    with pytest.raises(ValueError):
        load_workload(p)


def test_workload_validator():
    assert check_workload_jobs(JOBS, EnvironmentConfig(), WorkloadConfig()) == []
    bad = JOBS + [JobRecord(0, 0.0, 3, 99, 8, 0.0)]
    assert len(check_workload_jobs(bad, EnvironmentConfig(), WorkloadConfig())) >= 4


def test_event_log_roundtrip(tmp_path):
    p = tmp_path / "e.jsonl"
    r = EventRecord(1.5, EventType.DEFER, job_id=3, n_g=3, n_blocked=3, cpu_ram_blocked_ratio=1.0,
                    queue_len_by_gpu=(1, 0, 2))
    with EventLogWriter(p) as w:
        w.write(r)
        w.write(EventRecord(2.0, EventType.SELECT_CLUSTER, cpu_ram_blocked_ratio=None))
    got = list(read_event_log(p))
    assert got[0] == r and got[1].cpu_ram_blocked_ratio is None


def test_seed_substreams_stable_and_distinct():
    assert derive_seed(0, "cpu") == derive_seed(0, "cpu") != derive_seed(0, "ram")
    assert make_rng(5, "cpu").random() == make_rng(5, "cpu").random()


def test_run_episode_counts_steps():
    sim = CounterSim()
    sim.reset(JOBS)
    term, steps = run_episode(sim, FirstFitStub())
    assert steps == 2 * len(JOBS) and term.reason == "episode_complete"


def test_clone_contract_pass_and_detects_bug():
    assert check_clone_contract(CounterSim, FirstFitStub, JOBS) == []
    errs = check_clone_contract(BuggySim, FirstFitStub, JOBS)
    assert errs, "bo kiem tra phai phat hien clone chia se mutable state"
