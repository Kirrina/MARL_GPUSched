import json

import pytest

from gpusched.calibration.random_valid import calibrate_l_scale
from gpusched.contracts.config import EnvironmentConfig, ExperimentConfig
from gpusched.contracts.workload_file import JobRecord, WorkloadHeader, save_workload


def test_d1_l_scale_reproducible_train_only(tmp_path):
    cfg = ExperimentConfig(env=EnvironmentConfig(num_clusters=2, nodes_per_cluster=1))
    train = tmp_path / "train.json"
    header = WorkloadHeader(workload_id="train", seed=7)
    jobs = [JobRecord(i, 2.0 * i, 1, 2, 8, 1.0) for i in range(19)]
    jobs.append(JobRecord(19, 38.0, 4, 2, 8, 1.0))
    save_workload(train, header, jobs)

    seed = 31
    first_output = tmp_path / "calibrated_first.json"
    second_output = tmp_path / "calibrated_second.json"
    first_scale, first_diagnostics = calibrate_l_scale(cfg, train, first_output, seed)
    second_scale, second_diagnostics = calibrate_l_scale(cfg, train, second_output, seed)

    # Every job starts with idle clusters. The nineteen 1-GPU jobs give |dL|=1/64
    # and the 4-GPU job gives 1/4. Nearest-rank p95 selects sample 19, so only one clips.
    assert first_scale == second_scale == pytest.approx(1 / 64)
    assert first_diagnostics == second_diagnostics
    assert first_diagnostics["n_samples"] == len(jobs)
    assert first_diagnostics["clip_rate"] == pytest.approx(1 / 20)

    saved = ExperimentConfig.load(first_output)
    assert saved.frag.l_scale == first_scale
    assert saved.frag.l_scale_origin == "calibrated_random_valid"
    first_payload = json.loads(first_output.read_text(encoding="utf-8"))
    assert first_payload == json.loads(second_output.read_text(encoding="utf-8"))
    assert first_payload["calibration"]["workload_hash"] == header.content_hash
    assert first_payload["calibration"]["seed"] == seed


def test_d1_rejects_train_workload_without_allocations(tmp_path):
    train = tmp_path / "empty_train.json"
    output = tmp_path / "calibrated.json"
    save_workload(train, WorkloadHeader(workload_id="empty_train"), [])

    with pytest.raises(ValueError, match=r"(?i)sample|mẫu"):
        calibrate_l_scale(ExperimentConfig(), train, output, seed=31)

    assert not output.exists()
