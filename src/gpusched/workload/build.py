"""Cum 1 - T1.3 | CLI tao Workload File
python -m gpusched.workload.build --config configs/v1_default.json --kind synthetic --load 0.65 --seed 0 --out workloads/syn_065_s0.json
(--kind philly tu Cum 6). Moi file phai qua contracts.validators.check_workload_jobs truoc khi luu.
"""
from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    raise NotImplementedError("TODO(C1) T1.3")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
