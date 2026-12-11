"""Build local Philly C1, train variants, and T6.2 test workloads."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.validators import check_workload_jobs
from gpusched.contracts.workload_file import (
    WorkloadHeader,
    compute_content_hash,
    load_workload,
    save_workload,
)
from gpusched.workload.philly import preprocess_philly
from gpusched.workload.split import split_jobs_by_time
from gpusched.workload.synthetic import generate_synthetic


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v1_calibrated_philly.json"
MANIFEST_PATH = ROOT / "configs/t6_2_manifest.json"
TRACE_PATH = ROOT / "workloads/philly/trace-data/cluster_job_log"
OUTPUT_DIR = ROOT / "workloads/philly/t6_2"


def save_checked(path: Path, header: WorkloadHeader, jobs, cfg: ExperimentConfig) -> None:
    errors = check_workload_jobs(jobs, cfg.env, cfg.workload)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors[:8]))
    save_workload(path, header, jobs)


def make_split_header(source_header: WorkloadHeader, split_name: str, cfg: ExperimentConfig):
    return WorkloadHeader(
        workload_id=f"{source_header.workload_id}_{split_name}",
        seed=source_header.seed,
        generator_params={
            **source_header.generator_params,
            "time_split": split_name,
            "split_ratios": list(cfg.evaluation.split_ratios),
            "source_workload_id": source_header.workload_id,
            "source_content_hash": source_header.content_hash,
            "split_method": "chronological_by_arrival_time",
        },
        filter_stats=dict(source_header.filter_stats),
        trace_time_scale=source_header.trace_time_scale,
        contract_version=source_header.contract_version,
    )


def build() -> dict:
    if not TRACE_PATH.is_file():
        raise FileNotFoundError(
            f"Philly trace not found: {TRACE_PATH}\n"
            "Place cluster_job_log under workloads/philly/trace-data/."
        )

    cfg = ExperimentConfig.load(CONFIG_PATH)
    cfg.require_ready_for_training()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    train_dir = OUTPUT_DIR / "train_profiles"
    test_dir = OUTPUT_DIR / "test_profiles"
    for directory in (
        OUTPUT_DIR,
        train_dir,
        test_dir,
        ROOT / "workloads/philly/splits",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    source_header, source_jobs = preprocess_philly(
        TRACE_PATH,
        cfg,
        seed=cfg.seeds.workload_seed,
        n_jobs=cfg.env.episode_jobs_n,
        workload_id="philly_c1_s0",
    )
    splits = split_jobs_by_time(source_jobs, tuple(cfg.evaluation.split_ratios))

    # Check calibration before writing the large derived workload files.
    config_payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    expected_hash = config_payload.get("calibration", {}).get("workload_hash")
    train_hash = compute_content_hash(splits["train"])
    if expected_hash != train_hash:
        raise ValueError(
            "Calibration workload hash differs from regenerated Philly train split; "
            "recalibrate before building training workloads."
        )

    save_checked(ROOT / "workloads/philly/philly_c1.json", source_header, source_jobs, cfg)

    for name, jobs in splits.items():
        save_checked(
            ROOT / f"workloads/philly/splits/{name}.json",
            make_split_header(source_header, name, cfg),
            jobs,
            cfg,
        )
        save_checked(
            OUTPUT_DIR / f"philly_{name}.json",
            make_split_header(source_header, name, cfg),
            jobs,
            cfg,
        )

    # Homogeneous training variants use only the outer chronological train split.
    train_header, train_jobs = load_workload(OUTPUT_DIR / "philly_train.json")
    for demand in (1, 2, 4):
        jobs = [replace(job, gpu_req=demand) for job in train_jobs]
        header = WorkloadHeader(
            workload_id=f"philly_train_homogeneous_gpu{demand}",
            seed=train_header.seed,
            generator_params={
                **train_header.generator_params,
                "variant": "homogeneous_gpu_demand",
                "gpu_req": demand,
                "derived_from_workload_id": train_header.workload_id,
                "derived_from_content_hash": train_header.content_hash,
            },
            filter_stats=dict(train_header.filter_stats),
            trace_time_scale=train_header.trace_time_scale,
            contract_version=train_header.contract_version,
        )
        save_checked(train_dir / f"homogeneous_gpu{demand}.json", header, jobs, cfg)

    # Scale arrival spacing in the outer test split, preserving every duration.
    test_header, test_jobs = load_workload(OUTPUT_DIR / "philly_test.json")
    first_arrival = min(job.arrival_time for job in test_jobs)
    span = max(job.arrival_time for job in test_jobs) - first_arrival
    if span <= 0:
        raise ValueError("Philly test split must span positive time")

    gpu_seconds = sum(job.gpu_req * job.duration for job in test_jobs)
    empirical_load = gpu_seconds / (cfg.env.total_gpus * span)

    for load in (0.40, 0.65, 0.85):
        arrival_scale = empirical_load / load
        jobs = [
            replace(job, arrival_time=(job.arrival_time - first_arrival) * arrival_scale)
            for job in test_jobs
        ]
        header = WorkloadHeader(
            workload_id=f"philly_test_load_{int(load * 100):03d}",
            seed=test_header.seed,
            generator_params={
                **test_header.generator_params,
                "variant": "philly_trace_offered_load_scaled",
                "target_offered_load": load,
                "empirical_offered_load_before_scaling": empirical_load,
                "arrival_time_scale": arrival_scale,
                "duration_scaled": False,
                "derived_from_workload_id": test_header.workload_id,
                "derived_from_content_hash": test_header.content_hash,
            },
            filter_stats=dict(test_header.filter_stats),
            trace_time_scale=test_header.trace_time_scale,
            contract_version=test_header.contract_version,
        )
        save_checked(
            test_dir / f"philly_load_{int(load * 100):03d}.json",
            header,
            jobs,
            cfg,
        )

    # This synthetic, GPU-heavy workload is for stress testing only.
    stress_cfg = replace(
        cfg,
        workload=replace(cfg.workload, gpu_demand_probs=(0.10, 0.20, 0.70)),
    )
    stress_header, stress_jobs = generate_synthetic(
        stress_cfg,
        n_jobs=len(test_jobs),
        offered_load=0.85,
        seed=8085,
        workload_id="stress_mixed_gpu_heavy_085",
    )
    stress_header.generator_params.update(
        {
            "variant": "stress_mixed_test_only",
            "gpu_demand_probs": [0.10, 0.20, 0.70],
            "gpu_demand_order": [1, 2, 4],
        }
    )
    save_checked(test_dir / "stress_mixed_load_085.json", stress_header, stress_jobs, cfg)

    referenced_workloads = [
        *manifest["training_profiles"],
        *manifest["test_profiles"],
    ]
    missing = [
        profile["workload"]
        for profile in referenced_workloads
        if not (ROOT / profile["workload"]).is_file()
    ]
    if missing:
        raise FileNotFoundError("Manifest workload(s) missing: " + ", ".join(missing))

    return {
        "full_philly_jobs": len(source_jobs),
        "split_jobs": {name: len(jobs) for name, jobs in splits.items()},
        "training_profiles": len(manifest["training_profiles"]),
        "test_profiles": len(manifest["test_profiles"]),
        "calibration_train_hash": expected_hash,
        "empirical_test_load_before_scaling": empirical_load,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
