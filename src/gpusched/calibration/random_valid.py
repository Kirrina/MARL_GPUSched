"""Cum 5 - T5.1 | Calibration L_scale | Cam nang: phieu A6 | Spec: F10, D1 | Test: tests/calibration

TODO(C5):
  [ ] Chay RandomValid qua EventSimulator tren TRAINING workload voi l_scale tam 1.0; thu |Delta L| moi ALLOCATE.
  [ ] l_scale = max(formulas.percentile_nearest_rank(|dL|, 0.95), epsilon_l); ghi config JSON moi voi
      l_scale_origin = "calibrated_random_valid" + metadata (workload hash, seed). Val/test KHONG calibrate lai.
  [ ] Bao cao ty le clip cua dL_hat voi l_scale moi. Khong co mau nao => loi ro rang.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from ..contracts.config import ExperimentConfig


def calibrate_l_scale(cfg: ExperimentConfig, train_workload: str | Path, out_config: str | Path,
                      seed: int) -> Tuple[float, Dict[str, float]]:
    """Tra ve (l_scale, diagnostics{clip_rate, n_samples, ...})."""
    raise NotImplementedError("TODO(C5) T5.1")
