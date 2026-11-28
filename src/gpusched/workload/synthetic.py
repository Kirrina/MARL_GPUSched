"""Cum 1 - T1.3 | Synthetic workload C1 | Cam nang: phieu B1.1 | Spec: W01, W06, W07, D6 | Test: W06, D3, TST18 (synthetic)

TODO(C1):
  [ ] lambda = WorkloadConfig.arrival_rate(offered_load, env.total_gpus); inter-arrival ~ Exp(lambda)
      bang contracts.seeds.make_rng(seed, "interarrival"); gpu_req ~ gpu_demand_probs bang make_rng(seed, "gpu_demand").
  [ ] cpu/ram qua workload/cpu_ram.py (nhan "cpu", "ram" - doi seed CPU KHONG doi arrivals).
  [ ] duration = synthetic_duration_seconds (3.0, D6); source_label = "synthetic"; job_id 0..N-1 theo arrival.
  [ ] Header: workload_id, seed, generator_params (offered_load, lambda, n_jobs...); qua check_workload_jobs.
  [ ] Cung seed => cung bytes/hash; khong dung random toan cuc.
"""
from __future__ import annotations

from typing import List, Tuple

from ..contracts.config import ExperimentConfig
from ..contracts.workload_file import JobRecord, WorkloadHeader


def generate_synthetic(cfg: ExperimentConfig, *, n_jobs: int, offered_load: float, seed: int,
                       workload_id: str) -> Tuple[WorkloadHeader, List[JobRecord]]:
    raise NotImplementedError("TODO(C1) T1.3")
