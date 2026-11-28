"""Cum 5 - T5.3 | A2C trainer hai policy | Cam nang: phieu B3d | Spec: TR01-TR13 | Test: TST13 (that), IC2

TODO(C5):
  [ ] __init__: cfg.require_ready_for_training() (l_scale da calibrate + RewardConfig da ky); 4 mang + optimizer
      Actor/Critic rieng (TR10); RNG policy rieng; 2 buffer.
  [ ] collect_batch(sim): vong C2 (run_until_next_decision / apply_action), reward tu learning/rewards.py,
      dong JobTrajectory sau ALLOCATE; batch = N attempt hoan chinh; Terminal som => batch ngan hop le.
  [ ] train_one_update(sim): collect -> (terminal ? 0 : shadow.bootstrap_values) -> n-step/advantage rieng M va C
      -> loss actor + c_v*critic - c_e*entropy -> clip grad -> update DONG BO ca hai (TR11) -> diagnostics dict.
  [ ] V1: MOT environment (S10). Parallel env / tron episode la R5 - DEFER V2+, khong ap dung ngam.
"""
from __future__ import annotations

from typing import Dict

from ..contracts.config import ExperimentConfig


class A2CTrainer:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        raise NotImplementedError("TODO(C5) T5.3")

    def collect_batch(self, sim) -> int:
        raise NotImplementedError("TODO(C5) T5.3")

    def train_one_update(self, sim) -> Dict[str, float]:
        raise NotImplementedError("TODO(C5) T5.3")
