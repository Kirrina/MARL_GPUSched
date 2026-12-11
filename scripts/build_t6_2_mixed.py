import json
from collections import Counter

from pathlib import Path



from dataclasses import replace
from dataclasses import replace
from collections import Counter

from gpusched.contracts.seeds import make_rng
from gpusched.workload.synthetic import generate_synthetic
from gpusched.contracts.validators import check_workload_jobs
from gpusched.baselines.policies import BestFit
from gpusched.eval.evaluator import evaluate_run
from gpusched.experiments.run_baselines import run_one_baseline
from gpusched.workload.split import split_jobs_by_time
from gpusched.contracts.config import ExperimentConfig
from gpusched.contracts.workload_file import (
    compute_content_hash,
    load_workload,
    save_workload,
)
def sample_philly_runtimes(philly_train_jobs, *, n_jobs, seed):
    if not philly_train_jobs:
        raise ValueError("Không có job Philly train để lấy runtime.")

    runtime_pool = [
        job.duration
        for job in philly_train_jobs
        if job.duration > 0
    ]
    if not runtime_pool:
        raise ValueError("Runtime pool Philly train rỗng hoặc không hợp lệ.")

    rng = make_rng(seed, "runtime")
    return rng.choices(runtime_pool, k=n_jobs)

def rescale_arrivals_to_load(jobs, *, total_gpus, target_load):
    if not jobs:
        raise ValueError("Workload rỗng.")
    if total_gpus <= 0 or target_load <= 0:
        raise ValueError("total_gpus và target_load phải lớn hơn 0.")

    ordered = sorted(jobs, key=lambda job: (job.arrival_time, job.job_id))
    first_arrival = ordered[0].arrival_time
    arrival_span = ordered[-1].arrival_time - first_arrival

    if arrival_span <= 0:
        raise ValueError("Cần khoảng arrival_time dài hơn 0.")

    gpu_seconds = sum(job.gpu_req * job.duration for job in ordered)
    empirical_load = gpu_seconds / (total_gpus * arrival_span)
    arrival_scale = empirical_load / target_load

    scaled_jobs = [
        replace(
            job,
            arrival_time=(job.arrival_time - first_arrival) * arrival_scale,
        )
        for job in ordered
    ]

    return scaled_jobs, {
        "target_offered_load": target_load,
        "empirical_offered_load_before_scaling": empirical_load,
        "arrival_time_scale": arrival_scale,
        "duration_scaled": False,
    }


def generate_mixed_episode(
    cfg,
    *,
    profile_name,
    philly_train_jobs,
    n_jobs,
    offered_load,
    workload_seed,
    workload_id,
):
    demands = tuple(cfg.workload.gpu_demands)

    if profile_name == "synthetic_balanced":
        probabilities = tuple(1 / len(demands) for _ in demands)

    elif profile_name == "philly_like":
        counts = Counter(job.gpu_req for job in philly_train_jobs)
        total = sum(counts[demand] for demand in demands)
        if total == 0:
            raise ValueError("Philly train không có job GPU hợp lệ.")
        probabilities = tuple(counts[demand] / total for demand in demands)

    elif profile_name == "gpu_heavy":
        if demands != (1, 2, 4):
            raise ValueError("Profile gpu_heavy đang yêu cầu thứ tự GPU (1, 2, 4).")
        probabilities = (0.40, 0.30, 0.30)

    else:
        raise ValueError(f"Profile không hỗ trợ: {profile_name}")

    profile_cfg = replace(
        cfg,
        workload=replace(
            cfg.workload,
            gpu_demand_probs=probabilities,
        ),
    )

    header, jobs = generate_synthetic(
        profile_cfg,
        n_jobs=n_jobs,
        offered_load=offered_load,
        seed=workload_seed,
        workload_id=workload_id,
    )

    runtimes = sample_philly_runtimes(
        philly_train_jobs,
        n_jobs=n_jobs,
        seed=workload_seed,
    )
    jobs = [
        replace(job, duration=runtime)
        for job, runtime in zip(jobs, runtimes)
    ]

    jobs, load_info = rescale_arrivals_to_load(
        jobs,
        total_gpus=cfg.env.total_gpus,
        target_load=offered_load,
    )

    header.generator_params.update({
        "profile_family": profile_name,
        "gpu_demand_order": list(demands),
        "gpu_demand_probs": list(probabilities),
        "arrival_source": "synthetic_exponential",
        "runtime_source": "philly_train_trace",
        "runtime_sampling": "with_replacement",
        **load_info,
    })

    return header, jobs


def build_episode_workloads(
    cfg,
    *,
    philly_train_path,
    num_episodes,
    n_jobs,
    offered_load,
    workload_seed_base,
    output_dir,
):
    _philly_header, philly_train_jobs = load_workload(philly_train_path)

    # Với 10 episode: Philly-like có 4 episode; hai profile còn lại mỗi loại 3.
    profile_order = (
        "philly_like",
        "synthetic_balanced",
        "gpu_heavy",
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_rows = []

    for episode in range(num_episodes):
        profile_name = profile_order[episode % len(profile_order)]
        workload_seed = workload_seed_base + episode
        workload_id = f"t6_2_ep{episode:03d}_{profile_name}"
        workload_path = output_dir / f"episode_{episode:03d}.json"

        header, jobs = generate_mixed_episode(
            cfg,
            profile_name=profile_name,
            philly_train_jobs=philly_train_jobs,
            n_jobs=n_jobs,
            offered_load=offered_load,
            workload_seed=workload_seed,
            workload_id=workload_id,
        )

        errors = check_workload_jobs(jobs, cfg.env, cfg.workload)
        if errors:
            raise ValueError(
                f"{workload_path}: " + "; ".join(errors[:8])
            )

        save_workload(workload_path, header, jobs)

        demand_counts = Counter(job.gpu_req for job in jobs)
        episode_rows.append({
            "episode": episode,
            "profile": profile_name,
            "workload_seed": workload_seed,
            "workload_id": workload_id,
            "workload_path": str(workload_path.resolve()),
            "workload_hash": compute_content_hash(jobs),
            "offered_load": offered_load,
            "runtime_source": "philly_train_trace",
            "job_count": len(jobs),
            "gpu_demand_counts": {
                str(demand): demand_counts[demand]
                for demand in cfg.workload.gpu_demands
            },
        })

    manifest = {
        "policy_seeds": [0, 1, 2],
        "workload_seed_base": workload_seed_base,
        "num_episodes": num_episodes,
        "episodes": episode_rows,
    }
    manifest_path = output_dir / "episode_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return manifest_path


def build_validation_workloads(
    cfg,
    *,
    philly_train_path,
    n_jobs,
    workload_seed_base,
    output_dir,
):
    _header, philly_train_jobs = load_workload(philly_train_path)

    profiles = (
        "philly_like",
        "synthetic_balanced",
        "gpu_heavy",
    )
    offered_loads = (0.40, 0.65, 0.85)

    output_dir = Path(output_dir)
    records = []

    for profile_index, profile_name in enumerate(profiles):
        for load_index, offered_load in enumerate(offered_loads):
            workload_seed = (
                workload_seed_base + profile_index * 100 + load_index
            )
            workload_id = (
                f"t6_2_val_{profile_name}_load_{int(offered_load * 100):03d}"
            )
            workload_path = (
                output_dir
                / profile_name
                / f"load_{int(offered_load * 100):03d}.json"
            )
            workload_path.parent.mkdir(parents=True, exist_ok=True)

            header, jobs = generate_mixed_episode(
                cfg,
                profile_name=profile_name,
                philly_train_jobs=philly_train_jobs,
                n_jobs=n_jobs,
                offered_load=offered_load,
                workload_seed=workload_seed,
                workload_id=workload_id,
            )

            errors = check_workload_jobs(jobs, cfg.env, cfg.workload)
            if errors:
                raise ValueError(
                    f"{workload_path}: " + "; ".join(errors[:8])
                )

            save_workload(workload_path, header, jobs)
            records.append({
                "profile": profile_name,
                "offered_load": offered_load,
                "workload_seed": workload_seed,
                "workload_id": workload_id,
                "workload_path": str(workload_path.resolve()),
                "workload_hash": compute_content_hash(jobs),
            })

    manifest_path = output_dir / "validation_manifest.json"
    manifest_path.write_text(
        json.dumps({"workloads": records}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest_path

def build_best_fit_validation_reference(
    cfg,
    *,
    validation_manifest_path,
    output_dir,
):
    with Path(validation_manifest_path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)

    output_dir = Path(output_dir)
    references = []

    for item in manifest["workloads"]:
        workload_path = Path(item["workload_path"])
        header, jobs = load_workload(workload_path)

        log_path = (
            output_dir
            / "event_logs"
            / header.workload_id
            / "best_fit"
            / "seed_0.jsonl"
        )

        run_one_baseline(
            cfg=cfg,
            jobs=jobs,
            header=header,
            baseline_cls=BestFit,
            seed=0,
            log_path=log_path,
        )

        metrics = evaluate_run(workload_path, log_path, cfg)

        references.append({
            "profile": item["profile"],
            "offered_load": item["offered_load"],
            "workload_id": header.workload_id,
            "workload_hash": header.content_hash,
            "metrics": metrics,
        })

    reference_path = output_dir / "best_fit_validation.json"
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(
        json.dumps({"runs": references}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return reference_path



ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v1_calibrated_philly_pooled.json"
PHILLY_TRAIN_PATH = ROOT / "workloads/philly/t6_2/philly_train.json"
OUTPUT_ROOT = ROOT / "results/t6_2_profile_mix_shared"


def main():
    cfg = ExperimentConfig.load(CONFIG_PATH)
    cfg.require_ready_for_training()

    _header, philly_train_jobs = load_workload(PHILLY_TRAIN_PATH)

    splits = split_jobs_by_time(
        philly_train_jobs,
        tuple(cfg.evaluation.split_ratios),
    )
    n_train_jobs = len(splits["train"])

    train_manifest = build_episode_workloads(
        cfg,
        philly_train_path=PHILLY_TRAIN_PATH,
        num_episodes=cfg.training.num_episodes,
        n_jobs=n_train_jobs,
        offered_load=cfg.workload.default_offered_load,
        workload_seed_base=cfg.seeds.workload_seed + 100_000,
        output_dir=OUTPUT_ROOT / "inputs/train_episodes",
    )

    validation_manifest = build_validation_workloads(
        cfg,
        philly_train_path=PHILLY_TRAIN_PATH,
        n_jobs=5_000,
        workload_seed_base=cfg.seeds.workload_seed + 200_000,
        output_dir=OUTPUT_ROOT / "inputs/validation",
    )

    best_fit_reference = build_best_fit_validation_reference(
        cfg,
        validation_manifest_path=validation_manifest,
        output_dir=OUTPUT_ROOT / "validation_baselines",
    )

    print(json.dumps({
        "training_manifest": str(train_manifest),
        "validation_manifest": str(validation_manifest),
        "best_fit_reference": str(best_fit_reference),
        "training_episode_count": cfg.training.num_episodes,
        "training_jobs_per_episode": len(philly_train_jobs),
        "validation_workload_count": 9,
    }, indent=2))


if __name__ == "__main__":
    main()