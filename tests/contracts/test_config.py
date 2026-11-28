import json
import pytest
from gpusched.contracts.config import ExperimentConfig, RewardConfig, WorkloadConfig


def test_roundtrip(tmp_path):
    cfg = ExperimentConfig()
    p = tmp_path / "c.json"
    cfg.save(p)
    assert ExperimentConfig.load(p) == cfg
    assert ExperimentConfig.load(p).config_hash() == cfg.config_hash()


def test_defaults_match_spec_d5_d6():
    c = ExperimentConfig()
    assert (c.env.max_defer, c.env.episode_jobs_n) == (5, 500)
    assert (c.frag.alpha_ema, c.frag.lambda_queue) == (0.05, 1.0)
    assert c.workload.synthetic_duration_seconds == 3.0
    assert c.env.total_gpus == 48 and c.env.forward_count_max == 2


def test_invalid_values_rejected():
    with pytest.raises(ValueError):
        RewardConfig(beta=0.0).validate()
    with pytest.raises(ValueError):
        ExperimentConfig(workload=WorkloadConfig(cpu_choices=(1, 2, 4, 32)))
    with pytest.raises(KeyError):
        ExperimentConfig.from_dict({"env": {"khong_ton_tai": 1}})


def test_arrival_rate_matches_report():
    c = ExperimentConfig()
    lam = c.workload.arrival_rate(0.65, c.env.total_gpus)
    assert lam == pytest.approx(4.457, abs=1e-3)       # 0.65*48/7
    assert json.dumps(c.to_dict())                     # serializable
