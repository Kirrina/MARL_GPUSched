"""Cum 1 - T1.3 | Synthetic workload C1 | Cam nang: phieu B1.1 | Spec: W01, W06, W07, D6 | Test: W06, D3, TST18 (synthetic)

Da trien khai:
  - lambda = WorkloadConfig.arrival_rate(offered_load, env.total_gpus); inter-arrival ~ Exp(lambda)
      bang contracts.seeds.make_rng(seed, "interarrival"); gpu_req ~ gpu_demand_probs bang make_rng(seed, "gpu_demand").
  - cpu/ram qua workload/cpu_ram.py (nhan "cpu", "ram" - doi seed CPU KHONG doi arrivals).
  - duration = synthetic_duration_seconds (3.0, D6); source_label = "synthetic"; job_id 0..N-1 theo arrival.
  - Header ghi workload_id, seed va generator_params. CLI goi check_workload_jobs truoc khi luu.
  - Cung cau hinh, tham so va seed cho cung bytes/hash khi luu.
"""
from __future__ import annotations

from typing import List, Tuple

from ..contracts.config import ExperimentConfig
from ..contracts.workload_file import JobRecord, WorkloadHeader
from ..contracts.seeds import make_rng
from .cpu_ram import sample_cpu_ram


def generate_synthetic(cfg: ExperimentConfig, *, n_jobs: int, offered_load: float, seed: int,
                       workload_id: str) -> Tuple[WorkloadHeader, List[JobRecord]]:
  wl = cfg.workload
  arrival_rate = wl.arrival_rate(offered_load, cfg.env.total_gpus)

  arrival_rng = make_rng(seed, "interarrival")
  gpu_rng = make_rng(seed, "gpu_demand")
  cpu_ram = sample_cpu_ram(wl, n_jobs, seed)

  jobs: List[JobRecord] = []
  arrival_time = 0.0

  for job_id, (cpu_req, ram_req) in enumerate(cpu_ram):
    arrival_time += arrival_rng.expovariate(arrival_rate)
    gpu_req = gpu_rng.choices(
      wl.gpu_demands,
      weights=wl.gpu_demand_probs,
      k=1,
    )[0]

    jobs.append(
      JobRecord(
          job_id=job_id,
          arrival_time=arrival_time,
          gpu_req=gpu_req,
          cpu_req=cpu_req,
          ram_req=ram_req,
          duration=wl.synthetic_duration_seconds,
          source_label="synthetic",
      )
    )

  header = WorkloadHeader(
    workload_id=workload_id,
    seed=seed,
    generator_params={
        "offered_load": offered_load,
        "lambda": arrival_rate,
        "n_jobs": n_jobs,
    },
  )
  return header, jobs
