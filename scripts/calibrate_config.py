"""Calibrate L_scale on one training workload and write a config JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gpusched.calibration.random_valid import calibrate_l_scale, calibrate_l_scale_profiles
from gpusched.contracts.config import ExperimentConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate L_scale with Random Valid on a training workload."
    )
    parser.add_argument("--config", required=True, help="Base config with signed-off reward")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--manifest")
    source_group.add_argument("--train-workload")

    parser.add_argument("--windows-per-profile", type=int, default=4)
    parser.add_argument("--jobs-per-window", type=int, default=2000)
    parser.add_argument("--out", required=True, help="Output calibrated config JSON")
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.load(args.config)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parents[1]

    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = project_root / manifest_path

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        profiles = manifest.get("training_profiles")

        if not profiles:
            raise ValueError("Manifest thiếu training_profiles")

        resolved_profiles = []
        for profile in profiles:
            workload_path = Path(profile["workload"])
            if not workload_path.is_absolute():
                workload_path = project_root / workload_path

            if not workload_path.is_file():
                raise FileNotFoundError(workload_path)

            resolved_profiles.append({
                "name": profile["name"],
                "workload": str(workload_path),
            })

        l_scale, diagnostics = calibrate_l_scale_profiles(
            cfg,
            training_profiles=resolved_profiles,
            out_config=output_path,
            seed=args.seed,
            windows_per_profile=args.windows_per_profile,
            jobs_per_window=args.jobs_per_window,
        )
    else:
        workload_path = Path(args.train_workload)
        if not workload_path.is_absolute():
            workload_path = project_root / workload_path

        l_scale, diagnostics = calibrate_l_scale(
            cfg,
            train_workload=workload_path,
            out_config=output_path,
            seed=args.seed,
        )

    print(json.dumps({
        "output_config": str(output_path),
        "l_scale": l_scale,
        **diagnostics,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
