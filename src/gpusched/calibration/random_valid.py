"""Cum 5 - T5.1 | Calibration L_scale | Cam nang: phieu A6 | Spec: F10, D1 | Test: tests/calibration

TODO(C5):
  [ ] Chay RandomValid qua EventSimulator tren TRAINING workload voi l_scale tam 1.0; thu |Delta L| moi ALLOCATE.
  [ ] l_scale = max(formulas.percentile_nearest_rank(|dL|, 0.95), epsilon_l); ghi config JSON moi voi
      l_scale_origin = "calibrated_random_valid" + metadata (workload hash, seed). Val/test KHONG calibrate lai.
  [ ] Bao cao ty le clip cua dL_hat voi l_scale moi. Khong co mau nao => loi ro rang.
"""
from __future__ import annotations
from dataclasses import replace
import json

from pathlib import Path
from typing import Dict, Tuple

from ..contracts.config import ExperimentConfig


from gpusched.baselines.policies import RandomValid
from gpusched.contracts.runner import run_episode
from gpusched.contracts.workload_file import load_workload
from gpusched.sim.simulator import EventSimulator
from gpusched.contracts.decision import cluster_stats_names
from gpusched.contracts.enums import ActionType
from gpusched.contracts.formulas import delta_l, percentile_nearest_rank

def _collect_abs_delta_l_samples(cfg: ExperimentConfig, jobs, seed):
    calibration_cfg = replace(
        cfg, 
        frag=replace(cfg.frag, l_scale = 1.0),
    )
    env = cfg.env
    sim = EventSimulator(calibration_cfg)
    sim.reset(jobs)

    policy = RandomValid(
        gpu_per_node=env.gpu_per_node,
        cpu_per_node=env.cpu_per_node,
        ram_gib_per_node=env.ram_gib_per_node,
        seed=seed,
    )

    samples = []
    utilization_index = cluster_stats_names(env.gpu_per_node).index("u")

    def collect_sample(decision, action, result):
        if action.action_type != ActionType.ALLOCATE:
            return
        if result.final_cluster is None:
            raise RuntimeError("ALLOCATE successful but lacks final_cluster")

        utilization_before = [
            row[utilization_index] for row in decision.cluster_stats
        ]
        gpu_req = round(
            decision.job_features[0] * env.gpu_per_node
        )
        change = delta_l(
            utilization_before,
            result.final_cluster,
            gpu_req,
            env.cluster_gpus,
        )

        samples.append(abs(change))
    run_episode(sim, policy, on_step=collect_sample)
    return samples


def calibrate_l_scale_profiles(
    cfg,
    training_profiles,
    out_config,
    seed,
    windows_per_profile=4,
    jobs_per_window=2000,
):
    if not training_profiles:
        raise ValueError("Cần ít nhất một training profile")
    if windows_per_profile < 1 or jobs_per_window < 1:
        raise ValueError("Số cửa sổ và số job mỗi cửa sổ phải dương")

    pooled_samples = []
    profile_samples = {}
    workload_hashes = {}

    for profile_index, profile in enumerate(training_profiles):
        name = profile["name"]
        header, jobs = load_workload(profile["workload"])
        ordered = sorted(jobs, key=lambda job: (job.arrival_time, job.job_id))

        if not ordered:
            raise ValueError(f"Workload rỗng: {name}")

        window_size = min(jobs_per_window, len(ordered))
        max_start = len(ordered) - window_size

        if windows_per_profile == 1:
            starts = [max_start // 2]
        else:
            starts = sorted({
                round(i * max_start / (windows_per_profile - 1))
                for i in range(windows_per_profile)
            })

        samples_for_profile = []

        for window_index, start in enumerate(starts):
            window = ordered[start : start + window_size]
            first_arrival = window[0].arrival_time
            window = [
                replace(job, arrival_time=job.arrival_time - first_arrival)
                for job in window
            ]

            window_seed = seed + profile_index * windows_per_profile + window_index
            samples_for_profile.extend(
                _collect_abs_delta_l_samples(cfg, window, window_seed)
            )

        if not samples_for_profile:
            raise ValueError(f"Không thu được mẫu ΔL từ profile {name}")

        pooled_samples.extend(samples_for_profile)
        profile_samples[name] = samples_for_profile
        workload_hashes[name] = header.content_hash

    l_scale = max(
        percentile_nearest_rank(pooled_samples, 0.95),
        cfg.frag.epsilon_l,
    )

    per_profile = {
        name: {
            "n_samples": len(samples),
            "p95_abs_delta_l": percentile_nearest_rank(samples, 0.95),
            "clip_rate_at_new_scale": (
                sum(value > l_scale for value in samples) / len(samples)
            ),
        }
        for name, samples in profile_samples.items()
    }

    calibrated_cfg = replace(
        cfg,
        frag=replace(
            cfg.frag,
            l_scale=l_scale,
            l_scale_origin="calibrated_random_valid",
        ),
    )

    payload = calibrated_cfg.to_dict()
    payload["calibration"] = {
        "workload_hashes": workload_hashes,
        "seed": seed,
        "method": "random_valid_pooled_temporal_windows",
        "windows_per_profile": windows_per_profile,
        "jobs_per_window": jobs_per_window,
        "percentile": 0.95,
        "n_samples": len(pooled_samples),
        "clip_rate": sum(value > l_scale for value in pooled_samples)
        / len(pooled_samples),
        "per_profile": per_profile,
    }

    Path(out_config).write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return l_scale, payload["calibration"]

def calibrate_l_scale(cfg: ExperimentConfig, train_workload: str | Path, out_config: str | Path,
                      seed: int) -> Tuple[float, Dict[str, float]]:
    header, jobs = load_workload(train_workload)

    calibration_cfg = replace(cfg, frag = replace(cfg.frag, l_scale = 1.0))
    env = calibration_cfg.env

    sim = EventSimulator(calibration_cfg)
    sim.reset(jobs)

    policy = RandomValid(
        gpu_per_node=env.gpu_per_node,
        cpu_per_node=env.cpu_per_node,
        ram_gib_per_node=env.ram_gib_per_node, 
        seed = seed,
    )

    
    samples: list[float] = []
    utilization_index = cluster_stats_names(env.gpu_per_node).index("u")

    def collect_sample(decision, action, result):
        if action.action_type != ActionType.ALLOCATE:
            return

        cluster = result.final_cluster
        if cluster is None:
            raise RuntimeError("ALLOCATE successful but lack of final_cluster")

        utilization_before = [row[utilization_index] for row in decision.cluster_stats]
        gpu_req = round(decision.job_features[0] * env.gpu_per_node)
        change = delta_l(utilization_before, cluster, gpu_req, env.cluster_gpus)
        samples.append(abs(change))
    run_episode(sim, policy, on_step=collect_sample)

    if not samples:
        raise ValueError("Need any samples after ALLOCATE to calc l_scale")

    p95 = percentile_nearest_rank(samples, 0.95)
    l_scale = max(p95, cfg.frag.epsilon_l)

    n_clipped = sum(sample > l_scale for sample in samples)
    diagnostics = {
        "n_samples" : len(samples),
        "clip_rate" : n_clipped / len(samples),
    }

    calibrated_cfg = replace(
        cfg,
        frag = replace(
            cfg.frag,
            l_scale = l_scale,
            l_scale_origin = "calibrated_random_valid",
        ),
    )

    payload = calibrated_cfg.to_dict()
    payload["calibration"] = {
        "workload_hash":header.content_hash,
        "seed":seed,
    }

    Path(out_config).write_text(
        json.dumps(payload, indent = 2, sort_keys=True),
        encoding="utf-8",
    )
    return l_scale, diagnostics
