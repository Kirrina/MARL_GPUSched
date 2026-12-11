"""Cum 6 - T6.2 | Train + eval MARL nhieu seed / muc tai
TODO(C6): train tren train split, chon best tren validation, eval argmax tren test o 40/65/85% offered load;
ghi Event Log + checkpoint; bao cao mean + do dao dong qua >= 5 seed.
"""
import argparse
import json
import sys
import math
import re
import statistics
from pathlib import Path
from dataclasses import replace

from ..contracts.config import ExperimentConfig
from ..contracts.workload_file import WorkloadHeader, compute_content_hash, load_workload, save_workload
from ..contracts.runner import run_episode
from ..contracts.event_log import EventLogWriter, InMemoryEventLog, NullEventLog
from ..contracts import formulas
from ..contracts.enums import EventType
from ..learning.checkpoint import save_best_checkpoint, save_checkpoint, load_checkpoint
from ..learning.trainer import A2CTrainer
from ..sim.simulator import EventSimulator
from ..workload.split import split_jobs_by_time
from ..contracts.version import CONTRACT_VERSION
from ..eval.evaluator import evaluate_run

class RecordingLog:
    def __init__(self, path):
        self.records = []
        self.writer = EventLogWriter(path)

    def write(self, record):
        self.records.append(record)
        self.writer.write(record)

    def close(self):
        self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

class ArgmaxPolicy:
    name = "marl_argmax"

    def __init__(self, cfg, policies):
        self.cfg = cfg
        self.policies = policies.eval()

    def reset(self, seed: int) -> None:
        pass

    def select_action(self, decision):
        import torch

        from ..contracts.decision import SchedulingAction
        from ..contracts.enums import DecisionType
        from ..learning.masking import masked_distribution, select_action_index

        device = self.cfg.training.device

        def tensor(values):
            return torch.as_tensor(
                values, dtype=torch.float32, device=device
            )

        features = (
            tensor(decision.node_features),
            tensor(decision.cluster_stats),
            tensor(decision.job_features),
        )
        p_tilde = tensor(decision.p_tilde)

        with torch.inference_mode():
            if decision.decision_type == DecisionType.MANAGEMENT:
                logits = self.policies["management_actor"](*features)
                distribution = masked_distribution(
                    logits, decision.management_mask
                )
                action = select_action_index(
                    distribution, deterministic=True
                ).item()
                return SchedulingAction.select_cluster(action)

            logits = self.policies["cluster_actor"](
                *features,
                p_tilde,
                current_cluster=decision.current_cluster,
                q_j=decision.q_j,
                visited_flags=tensor(decision.visited_flags),
                alloc_delta_f=tensor(decision.alloc_delta_f),
            )
            mask = list(decision.alloc_mask) + list(decision.forward_mask)
            distribution = masked_distribution(logits, mask)
            action = select_action_index(
                distribution, deterministic=True
            ).item()

            if action < len(decision.alloc_mask):
                return SchedulingAction.allocate(action)
            return SchedulingAction.forward(action - len(decision.alloc_mask))




def evaluate_mixed_validation_workload(
    cfg,
    trainer,
    workload_item,
    *,
    seed,
    index,
):
    workload_path = Path(workload_item["workload_path"])
    header, jobs = load_workload(workload_path)

    if header.content_hash != workload_item["workload_hash"]:
        raise ValueError(
            f"Validation workload hash không khớp: {workload_path}"
        )

    log = InMemoryEventLog()
    sim = EventSimulator(cfg, event_log=log)
    sim.reset(
        jobs,
        episode_id=seed * 1_000_000 + 900_000 + index,
    )

    terminal, steps = run_episode(
        sim,
        ArgmaxPolicy(cfg, trainer.policies),
    )

    metrics = validation_metrics(
        jobs,
        log.records,
        cfg,
        terminal.sim_time,
    )

    unschedulable_count = sum(
        record.event_type == EventType.UNSCHEDULABLE
        for record in log.records
    )

    return {
        "profile": workload_item["profile"],
        "offered_load": workload_item["offered_load"],
        "workload_id": header.workload_id,
        "workload_hash": header.content_hash,
        "steps": steps,
        "unschedulable_count": unschedulable_count,
        "metrics": metrics,
    }

def validate_mixed_profiles(
    cfg,
    trainer,
    *,
    validation_manifest_path,
    best_fit_reference_path,
    seed,
):
    with Path(validation_manifest_path).open(encoding="utf-8") as stream:
        validation_manifest = json.load(stream)

    with Path(best_fit_reference_path).open(encoding="utf-8") as stream:
        best_fit_reference = json.load(stream)

    best_fit_by_hash = {
        row["workload_hash"]: row
        for row in best_fit_reference["runs"]
    }

    rows_by_profile = {}

    for index, item in enumerate(validation_manifest["workloads"]):
        marl_row = evaluate_mixed_validation_workload(
            cfg,
            trainer,
            item,
            seed=seed,
            index=index,
        )

        best_fit_row = best_fit_by_hash.get(marl_row["workload_hash"])
        if best_fit_row is None:
            raise ValueError(
                f"Thiếu Best Fit reference cho {marl_row['workload_hash']}"
            )

        rows_by_profile.setdefault(item["profile"], []).append(
            (marl_row, best_fit_row)
        )

    if set(rows_by_profile) != {
        "philly_like",
        "synthetic_balanced",
        "gpu_heavy",
    }:
        raise ValueError("Validation phải có đủ ba profile mixed.")

    epsilon_f = 1e-8
    profile_scores = {}

    for profile, pairs in rows_by_profile.items():
        if len(pairs) != 3:
            raise ValueError(f"{profile} cần đúng 3 workload validation.")

        marl_f_mean = statistics.mean(
            marl["metrics"]["f_eval"] for marl, _ in pairs
        )
        best_fit_f_mean = statistics.mean(
            best_fit["metrics"]["f_eval"] for _, best_fit in pairs
        )
        f_ratio = marl_f_mean / (best_fit_f_mean + epsilon_f)

        marl_wait_mean = statistics.mean(
            marl["metrics"]["waiting_mean"] for marl, _ in pairs
        )
        best_fit_wait_mean = statistics.mean(
            best_fit["metrics"]["waiting_mean"] for _, best_fit in pairs
        )

        feasibility_ok = all(
            marl["metrics"]["feasibility_rate"] == 1.0
            for marl, _ in pairs
        )
        unschedulable_ok = all(
            marl["unschedulable_count"] == 0
            for marl, _ in pairs
        )
        completed_ok = all(
            marl["metrics"]["all_completed"]
            for marl, _ in pairs
        )
        waiting_over_110 = (
            marl_wait_mean > best_fit_wait_mean * 1.10 + 1e-9
        )
        reported_metric_names = (
            "b4",
            "load_imbalance",
            "waiting_mean",
            "waiting_p95",
        )

        reported_metrics = {
            "marl": {
                name: statistics.mean(
                    marl["metrics"][name] for marl, _ in pairs
                )
                for name in reported_metric_names
            },
            "best_fit": {
                name: statistics.mean(
                    best_fit["metrics"][name] for _, best_fit in pairs
                )
                for name in reported_metric_names
            },
        }
        profile_scores[profile] = {
            "f_marl_mean": marl_f_mean,
            "f_best_fit_mean": best_fit_f_mean,
            "f_ratio": f_ratio,
            "waiting_marl_mean": marl_wait_mean,
            "waiting_best_fit_mean": best_fit_wait_mean,
            "feasibility_ok": feasibility_ok,
            "unschedulable_ok": unschedulable_ok,
            "completed_ok": completed_ok,
            "waiting_over_110_best_fit": waiting_over_110,
            "reported_metrics": reported_metrics,
            "eligible": feasibility_ok and unschedulable_ok and completed_ok,
        }

    return {
        "selection_score": statistics.mean(
            result["f_ratio"] for result in profile_scores.values()
        ),
        "epsilon_f": epsilon_f,
        "eligible": all(
            result["eligible"] for result in profile_scores.values()
        ),
        "profiles": profile_scores,
    }

def validation_metrics(jobs, records, cfg, terminal_time: float) -> dict:
    if not jobs:
        raise ValueError("Workload validation rỗng.")

    jobs_by_id = {job.job_id: job for job in jobs}
    free = [
        [cfg.env.gpu_per_node] * cfg.env.nodes_per_cluster
        for _ in range(cfg.env.num_clusters)
    ]
    p_eval = tuple(cfg.frag.p_init)
    previous_time = 0.0
    f_area = 0.0
    b4_area = 0.0
    load_imbalance_area = 0.0
    allocated_at = {}
    unschedulable = 0

    def current_f_eval() -> float:
        return sum(
            formulas.fragmentation(
                gpu_free, p_eval, cfg.workload.gpu_demands
            )
            for cluster in free
            for gpu_free in cluster
        )
    def current_b4() -> float:
        flat_free = [gpu_free for cluster in free for gpu_free in cluster]
        return formulas.b4(
            flat_free,
            cfg.env.gpu_per_node,
            cfg.evaluation.epsilon_b,
        )

    def current_load_imbalance() -> float:
        cluster_utils = [
            1.0 - sum(cluster_free)
            / (cfg.env.nodes_per_cluster * cfg.env.gpu_per_node)
            for cluster_free in free
        ]
        return formulas.load_imbalance(cluster_utils)
    for record in records:
        event_time = max(previous_time, record.time)
        dt = event_time - previous_time
        f_area += current_f_eval() * dt
        b4_area += current_b4() * dt
        load_imbalance_area += current_load_imbalance() * dt
        previous_time = event_time
        if record.event_type == EventType.ARRIVAL:
            job = jobs_by_id[record.job_id]
            p_eval = formulas.ema_update(
                p_eval,
                job.gpu_req,
                cfg.workload.gpu_demands,
                cfg.frag.alpha_ema,
            )
        elif record.event_type in (EventType.ALLOCATE, EventType.COMPLETE):
            if record.cluster is not None and record.node is not None:
                free[record.cluster][record.node] = record.gpu_free_after
            if record.event_type == EventType.ALLOCATE:
                allocated_at.setdefault(record.job_id, record.time)
        elif record.event_type == EventType.UNSCHEDULABLE:
            unschedulable += 1

    tail = max(0.0, terminal_time - previous_time)
    f_area += current_f_eval() * tail
    b4_area += current_b4() * tail
    load_imbalance_area += current_load_imbalance() * tail

    if terminal_time > 0:
        f_eval = f_area / terminal_time
        b4_eval = b4_area / terminal_time
        load_imbalance_eval = load_imbalance_area / terminal_time
    else:
        f_eval = current_f_eval()
        b4_eval = current_b4()
        load_imbalance_eval = current_load_imbalance()

    completed_ids = {
        record.job_id
        for record in records
        if record.event_type == EventType.COMPLETE
        and record.job_id is not None
    }

    waits = [
        max(0.0, allocated_at[job.job_id] - job.arrival_time)
        for job in jobs
        if job.job_id in allocated_at
    ]
    if not waits:
        raise RuntimeError("Validation không allocate được job nào.")

    return {
        "f_eval": f_eval,
        "feasibility_rate": len(allocated_at) / len(jobs),
        "waiting_mean": sum(waits) / len(waits),
        "waiting_p95": formulas.percentile_nearest_rank(waits, 0.95),
        "completed_count": len(completed_ids),
        "job_count": len(jobs),
        "all_completed": len(completed_ids) == len(jobs),
        "b4": b4_eval,
        "load_imbalance": load_imbalance_eval,
    }

def validate_manifest(manifest: object, cfg: ExperimentConfig, project_root: Path) -> dict:
    if not isinstance(manifest, dict):
        raise ValueError("Manifest phải là JSON object.")

    ratios = manifest.get("split_ratios", list(cfg.evaluation.split_ratios))
    if not isinstance(ratios, list) or len(ratios) != 3:
        raise ValueError("split_ratios phải có 3 số: train, validation, test.")

    try:
        ratios = tuple(float(value) for value in ratios)
    except (TypeError, ValueError) as exc:
        raise ValueError("split_ratios phải chứa số.") from exc

    if any(not math.isfinite(value) or value <= 0 for value in ratios):
        raise ValueError("Mỗi split ratio phải là số hữu hạn và lớn hơn 0.")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Tổng split_ratios phải bằng 1.")

    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 5:
        raise ValueError("T6.2 cần ít nhất 5 seed.")
    if any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Mỗi seed phải là số nguyên không âm.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Danh sách seed không được trùng.")

    def check_name(value: object, field: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"{field} chỉ được dùng chữ, số, '_' hoặc '-'.")
        return value

    def check_workload(value: object, field: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} phải là đường dẫn workload.")
        path = Path(value)
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy {field}: {path}")
        return path

    raw_training = manifest.get("training_profiles")
    if not isinstance(raw_training, list) or not raw_training:
        raise ValueError("training_profiles phải là danh sách không rỗng.")

    training_profiles = []
    training_names = set()
    for index, profile in enumerate(raw_training):
        field = f"training_profiles[{index}]"
        if not isinstance(profile, dict):
            raise ValueError(f"{field} phải là object.")

        name = check_name(profile.get("name"), f"{field}.name")
        if name in training_names:
            raise ValueError(f"Training profile bị lặp: {name}")
        training_names.add(name)

        training_profiles.append({
            "name": name,
            "workload": check_workload(profile.get("workload"), f"{field}.workload"),
        })

    raw_tests = manifest.get("test_profiles")
    if not isinstance(raw_tests, list) or not raw_tests:
        raise ValueError("test_profiles phải là danh sách không rỗng.")

    primary_name = check_name(
        manifest.get("primary_test_profile", "philly_mixed"),
        "primary_test_profile",
    )
    stress_name = check_name(
        manifest.get("stress_test_profile", "stress_mixed"),
        "stress_test_profile",
    )
    if stress_name in training_names:
        raise ValueError("stress_mixed chỉ dùng để test, không đưa vào train.")

    test_profiles = []
    test_keys = set()
    primary_loads = set()

    for index, profile in enumerate(raw_tests):
        field = f"test_profiles[{index}]"
        if not isinstance(profile, dict):
            raise ValueError(f"{field} phải là object.")

        name = check_name(profile.get("name"), f"{field}.name")
        load = profile.get("offered_load")
        if isinstance(load, bool) or not isinstance(load, (int, float)):
            raise ValueError(f"{field}.offered_load phải là số.")
        load = float(load)
        if not math.isfinite(load) or load <= 0:
            raise ValueError(f"{field}.offered_load phải hữu hạn và lớn hơn 0.")

        key = (name, load)
        if key in test_keys:
            raise ValueError(f"Profile/load bị lặp: {name}, {load}")
        test_keys.add(key)

        test_profiles.append({
            "name": name,
            "offered_load": load,
            "workload": check_workload(profile.get("workload"), f"{field}.workload"),
        })
        if name == primary_name:
            primary_loads.add(load)

    required_loads = (0.40, 0.65, 0.85)
    if any(
        not any(math.isclose(found, wanted, abs_tol=1e-9) for found in primary_loads)
        for wanted in required_loads
    ):
        raise ValueError(
            f"{primary_name} cần test ở offered load 0.40, 0.65 và 0.85."
        )

    return {
        "split_ratios": ratios,
        "seeds": seeds,
        "training_profiles": training_profiles,
        "test_profiles": test_profiles,
        "primary_test_profile": primary_name,
        "stress_test_profile": stress_name,
    }

def restore_trainer_state(trainer, state):
    for name, policy in trainer.policies.items():
        policy.load_state_dict(state["policies"][name])

    optimizers = {
        "management_actor": trainer.management_actor_optimizer,
        "management_critic": trainer.management_critic_optimizer,
        "cluster_actor": trainer.cluster_actor_optimizer,
        "cluster_critic": trainer.cluster_critic_optimizer,
    }
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(state["optimizers"][name])

    trainer.policy_version = state["policy_version"]
    trainer.management_rng.set_state(state["management_rng_state"])
    trainer.cluster_rng.set_state(state["cluster_rng_state"])

    import torch
    torch.set_rng_state(state["torch_rng_state"])

def trainer_state(trainer):
    import torch

    return {
        "policies": {
            name: model.state_dict()
            for name, model in trainer.policies.items()
        },
        "optimizers": {
            "management_actor": trainer.management_actor_optimizer.state_dict(),
            "management_critic": trainer.management_critic_optimizer.state_dict(),
            "cluster_actor": trainer.cluster_actor_optimizer.state_dict(),
            "cluster_critic": trainer.cluster_critic_optimizer.state_dict(),
        },
        "policy_version": trainer.policy_version,
        "management_rng_state": trainer.management_rng.get_state(),
        "cluster_rng_state": trainer.cluster_rng.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


def _validation_wait_ratio(validation):
    profiles = validation["profiles"].values()
    return statistics.mean(
        row["waiting_marl_mean"]
        / max(row["waiting_best_fit_mean"], 1e-8)
        for row in profiles
    )


def choose_mixed_validation_checkpoint(candidate_paths):
    candidates = []

    for path in candidate_paths:
        checkpoint = load_checkpoint(path)
        selection = checkpoint["metadata"]["validation_selection"]

        if selection["eligible"]:
            candidates.append((Path(path), selection))

    if not candidates:
        raise RuntimeError("Không có checkpoint nào đạt điều kiện bắt buộc.")

    best_score = min(
        selection["selection_score"]
        for _, selection in candidates
    )
    tied = [
        item for item in candidates
        if item[1]["selection_score"] - best_score < 0.01
    ]

    return min(
        tied,
        key=lambda item: _validation_wait_ratio(item[1]),
    )[0]

def train_seed_mixed(
    cfg,
    seed,
    *,
    episode_manifest_path,
    validation_manifest_path,
    best_fit_reference_path,
    output_dir,
):
    run_cfg = replace(
        cfg,
        seeds=replace(cfg.seeds, network_seed=seed, policy_seed=seed),
    )
    trainer = A2CTrainer(run_cfg)

    with Path(episode_manifest_path).open(encoding="utf-8") as stream:
        episode_manifest = json.load(stream)
    episodes = episode_manifest["episodes"]

    if len(episodes) != run_cfg.training.num_episodes:
        raise ValueError(
            f"Manifest có {len(episodes)} episode, "
            f"config yêu cầu {run_cfg.training.num_episodes}."
        )

    output_dir = Path(output_dir)
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    summary_dir = seed_dir / "episode_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir = seed_dir / "selection_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    latest_path = seed_dir / "latest.pt"
    best_path = seed_dir / "best.pt"
    start_episode = 0

    if latest_path.is_file():
        checkpoint = load_checkpoint(latest_path)
        metadata = checkpoint["metadata"]
        completed_episode = metadata.get("completed_episode")

        if metadata.get("checkpoint_kind") != "episode_boundary":
            raise RuntimeError("latest.pt không phải checkpoint cuối episode.")
        if metadata.get("training_protocol") != "mixed_profiles_v1":
            raise RuntimeError("latest.pt không thuộc protocol mixed mới.")
        if metadata.get("seed") != seed:
            raise RuntimeError("latest.pt thuộc seed khác.")
        if metadata.get("config_hash") != run_cfg.config_hash():
            raise RuntimeError("Config hash của latest.pt không khớp.")
        if not isinstance(completed_episode, int) or not (
            0 <= completed_episode < len(episodes)
        ):
            raise RuntimeError("completed_episode trong latest.pt không hợp lệ.")

        previous = episodes[completed_episode]
        if (
            metadata.get("train_profile") != previous["profile"]
            or metadata.get("train_workload_hash") != previous["workload_hash"]
        ):
            raise RuntimeError("Workload trong latest.pt không khớp manifest.")

        restore_trainer_state(trainer, checkpoint["training_state"])
        start_episode = completed_episode + 1

    for episode in range(start_episode, len(episodes)):
        item = episodes[episode]
        header, jobs = load_workload(item["workload_path"])

        if header.content_hash != item["workload_hash"]:
            raise ValueError(f"Hash train workload sai ở episode {episode}.")

        sim = EventSimulator(run_cfg, event_log=NullEventLog())
        sim.reset(
            jobs,
            episode_id=seed * 1_000_000 + episode,
        )

        while True:
            diagnostics = trainer.train_one_update(sim)
            if trainer.last_batch_terminal:
                break

        selection = validate_mixed_profiles(
            run_cfg,
            trainer,
            validation_manifest_path=validation_manifest_path,
            best_fit_reference_path=best_fit_reference_path,
            seed=seed,
        )

        metadata = {
            "seed": seed,
            "episode": episode,
            "policy_version": trainer.policy_version,
            "config_hash": run_cfg.config_hash(),
            "training_protocol": "mixed_profiles_v1",
            "train_profile": item["profile"],
            "train_workload_hash": header.content_hash,
            "train_workload_seed": item["workload_seed"],
            "validation_selection": selection,
            "l_scale": run_cfg.frag.l_scale,
            "l_scale_origin": run_cfg.frag.l_scale_origin,
            "last_training_diagnostics": diagnostics,
        }

        if selection["eligible"]:
            candidate_path = candidate_dir / f"episode_{episode:03d}.pt"
            save_checkpoint(
                candidate_path,
                training_state=trainer_state(trainer),
                metadata=metadata,
            )
        summary = {
            **metadata,
            "train_job_count": len(jobs),
            "train_offered_load": item["offered_load"],
            "runtime_source": item["runtime_source"],
        }
        summary_path = summary_dir / f"episode_{episode:03d}.json"
        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
                sort_keys=True,
                default=lambda value: (
                    value.item() if hasattr(value, "item") else str(value)
                ),
            ),
            encoding="utf-8",
        )

        save_checkpoint(
            latest_path,
            training_state=trainer_state(trainer),
            metadata={
                **metadata,
                "completed_episode": episode,
                "checkpoint_kind": "episode_boundary",
            },
        )

    candidate_paths = sorted(candidate_dir.glob("episode_*.pt"))
    selected_path = choose_mixed_validation_checkpoint(candidate_paths)
    selected = load_checkpoint(selected_path)

    save_checkpoint(
        best_path,
        training_state=selected["training_state"],
        metadata=selected["metadata"],
    )

    return best_path

def run_test_profile(cfg, trainer, profile, seed, seed_dir, index):
    header, jobs = load_workload(profile["workload"])
    log_path = seed_dir / "test_events" / (
        f"{profile['name']}_load_{profile['offered_load']:.2f}.jsonl"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with RecordingLog(log_path) as event_log:
        sim = EventSimulator(cfg, event_log=event_log)
        episode_id = seed * 1_000_000 + 700_000 + index
        sim.reset(jobs, episode_id=episode_id)
        terminal, steps = run_episode(
            sim,
            ArgmaxPolicy(cfg, trainer.policies),
        )
        records = list(event_log.records)

    metadata = {
        "baseline": "marl_argmax",
        "seed": seed,
        "config_hash": cfg.config_hash(),
        "workload_id": header.workload_id,
        "workload_hash": header.content_hash,
        "contract_version": CONTRACT_VERSION,
        "steps": steps,
        "terminal_time": terminal.sim_time,
        "event_log": str(log_path),
    }

    metadata_path = log_path.with_suffix(".meta.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    metrics = evaluate_run(profile["workload"], log_path, cfg)
    return {
        "seed": seed,
        "profile": profile["name"],
        "offered_load": profile["offered_load"],
        "workload_id": header.workload_id,
        "workload_hash": header.content_hash,
        "steps": steps,
        "event_log": str(log_path),
        "metrics": metrics,
    }


def summarize_metric_values(values):
    valid = [
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]

    return {
        "mean": statistics.mean(valid) if valid else None,
        "stdev": statistics.stdev(valid) if len(valid) > 1
        else 0.0 if valid else None,
        "n": len(valid),
    }

def run_experiments(cfg, plan, output_dir, *, episode_manifest_path, validation_manifest_path, best_fit_reference_path):
    rows = []

    for seed in plan["seeds"]:
        #best_path = train_seed(cfg, seed, prepared, output_dir)
        run_cfg = replace(
            cfg,
            seeds=replace(cfg.seeds, network_seed=seed, policy_seed=seed),
        )
        best_path = train_seed_mixed(
            cfg,
            seed,
            episode_manifest_path=episode_manifest_path,
            validation_manifest_path=validation_manifest_path,
            best_fit_reference_path=best_fit_reference_path,
            output_dir=output_dir,
        )

        trainer = A2CTrainer(run_cfg)
        checkpoint = load_checkpoint(best_path)
        policy_states = checkpoint["training_state"]["policies"]
        for policy_name, policy in trainer.policies.items():
            policy.load_state_dict(policy_states[policy_name])

        seed_dir = output_dir / f"seed_{seed}"
        for index, profile in enumerate(plan["test_profiles"]):
            rows.append(
                run_test_profile(
                    run_cfg,
                    trainer,
                    profile,
                    seed,
                    seed_dir,
                    index,
                )
            )

    groups = {}
    for row in rows:
        key = (row["profile"], row["offered_load"])
        groups.setdefault(key, []).append(row)

    summary = []
    for (profile, load), group in sorted(groups.items()):
        metric_names = group[0]["metrics"].keys()
        summary.append({
            "profile": profile,
            "offered_load": load,
            "seed_count": len(group),
                        "metrics": {
                name: summarize_metric_values(
                    row["metrics"].get(name) for row in group
                )
                for name in metric_names
            },
        })

    (output_dir / "test_results.json").write_text(
        json.dumps(
            {
                "config_hash": cfg.config_hash(),
                "runs": rows,
                "summary": summary,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate MARL policies for T6.2."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episode-manifest", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--best-fit-reference", required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args(argv)

    try:
        cfg = ExperimentConfig.load(args.config)
        cfg.require_ready_for_training()

        manifest_path = Path(args.manifest)
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        project_root = Path(__file__).resolve().parents[3]
        plan = validate_manifest(manifest, cfg, project_root)
        if args.seeds is not None:
            if not set(args.seeds).issubset(set(plan["seeds"])):
                raise ValueError("--seeds phải nằm trong seeds của manifest.")
            plan["seeds"] = args.seeds

        output_dir = Path(args.out)
        output_dir.mkdir(parents=True, exist_ok=True)

        cfg.save(output_dir / "config_snapshot.json")
        (output_dir / "manifest_snapshot.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        run_experiments(
            cfg,
            plan,
            output_dir,
            episode_manifest_path=args.episode_manifest,
            validation_manifest_path=args.validation_manifest,
            best_fit_reference_path=args.best_fit_reference,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"run_marl: {exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
