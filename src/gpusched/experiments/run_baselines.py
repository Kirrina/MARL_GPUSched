"""Cum 4 - T4.2 | Chay 4 baseline tren cung workload, ghi Event Log
python -m gpusched.experiments.run_baselines --config configs/v1_default.json --workloads workloads/x.json --out results/
TODO(C4): moi (workload, baseline, seed): EventSimulator MOI + EventLogWriter rieng; contracts.runner.run_episode;
luu config_hash, workload hash, seed, CONTRACT_VERSION canh log.
"""
import json
import sys
import argparse
from pathlib import Path

from ..baselines.policies import ALL_BASELINES
from ..contracts.config import ExperimentConfig
from ..contracts.event_log import EventLogWriter
from ..contracts.runner import run_episode
from ..contracts.version import CONTRACT_VERSION
from ..contracts.workload_file import load_workload
from ..sim.simulator import EventSimulator

def run_one_baseline(cfg, jobs, header, baseline_cls, seed, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    policy = baseline_cls(
        gpu_per_node = cfg.env.gpu_per_node,
        cpu_per_node = cfg.env.cpu_per_node,
        ram_gib_per_node = cfg.env.ram_gib_per_node,
        seed = seed,
    )

    policy.reset(seed)

    with EventLogWriter(log_path) as event_log:
        sim = EventSimulator(cfg, event_log=event_log)
        sim.reset(jobs, episode_id=seed)
        terminal, steps = run_episode(sim, policy)
    metadata = {
        "baseline": baseline_cls.name,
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
    return metadata

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run baselines on shared workloads.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--workloads", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", nargs="+", type=int)

    args = parser.parse_args(argv)

    try:
        cfg = ExperimentConfig.load(args.config)
        seeds = args.seeds
        if seeds is None:
            start = cfg.seeds.baseline_seed
            seeds = list(range(start, start + cfg.evaluation.num_eval_seeds))

        if not seeds or any(seed < 0 for seed in seeds):
            raise ValueError("List of seed must be positive")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Mustn't duplicate seed")

        output_dir = Path(args.out)

        for workload_path in args.workloads:
            header, jobs = load_workload(workload_path)

            for baseline_cls in ALL_BASELINES:
                for seed in seeds:
                    log_path = (output_dir/header.workload_id/baseline_cls.name/f"seed_{seed}.jsonl")
                    result = run_one_baseline(
                        cfg=cfg,
                        jobs=jobs,
                        header=header,
                        baseline_cls=baseline_cls,
                        seed=seed,
                        log_path=log_path
                        )
                    print(
                        f"{result['baseline']} | "
                        f"{header.workload_id} | seed={seed} | "
                        f"steps={result['steps']}"
                    )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"run_baselines: {exc}", file=sys.stderr)
        return 2
    return 0



if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
