"""Cum 1 - T1.3 | CLI tao Workload File
python -m gpusched.workload.build --config configs/v1_default.json --kind synthetic --load 0.65 --seed 0 --out workloads/syn_065_s0.json
(--kind philly tu Cum 6). Moi file phai qua contracts.validators.check_workload_jobs truoc khi luu.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from ..contracts.config import ExperimentConfig
from ..contracts.validators import check_workload_jobs
from ..contracts.workload_file import save_workload
from .synthetic import generate_synthetic

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Build a synthetic workload")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--kind", choices=("synthetic",), default="synthetic")
    parser.add_argument("--load", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if not math.isfinite(args.load) or args.load <= 0:
        parser.error("--load must be a finite number greater than 0")

    cfg = ExperimentConfig.load(args.config)
    header, jobs = generate_synthetic(
        cfg,
        n_jobs=cfg.env.episode_jobs_n,
        offered_load=args.load,
        seed=args.seed,
        workload_id=args.out.stem,
    )

    errors = check_workload_jobs(jobs, cfg.env, cfg.workload)
    if errors:
        parser.error("\n".join(errors))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_workload(args.out, header, jobs)
    return 0
if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
