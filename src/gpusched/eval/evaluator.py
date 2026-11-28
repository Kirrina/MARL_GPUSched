"""Cum 4 - T4.3 | Evaluator: doc C1 + C3 -> bang metric | Cam nang: phieu B4 | Spec: EV01-EV12 | Test: IC1

TODO(C4):
  [ ] evaluate_run(workload_path, log_path, cfg): kiem hash C1, goi metrics.py, tra dict metric (finite hoac None = N/A).
  [ ] So sanh nhieu scheduler: cung C1 hash, moi scheduler mot log rieng; ghi CSV results/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from ..contracts.config import ExperimentConfig


def evaluate_run(workload_path: str | Path, log_path: str | Path, cfg: ExperimentConfig) -> Dict[str, Optional[float]]:
    raise NotImplementedError("TODO(C4) T4.3")
