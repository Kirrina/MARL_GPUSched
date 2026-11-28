"""Cum 5 - T5.4 | Checkpoint | Cam nang: phieu B3d/A.15 | Spec: TR14, EV11 | Test: TST20

TODO(C5):
  [ ] save: 4 mang, optimizer, update index/policy version, seeds + RNG state, config snapshot (config_hash),
      workload hash, l_scale + origin, metric validation, CONTRACT_VERSION. Hai loai: latest, best.
  [ ] best CHI chon theo validation (F_eval + feasibility/deadlock/waiting), KHONG theo test.
  [ ] load roi chay argmax => hanh dong giong het tren cung fixture.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def save_checkpoint(path: str | Path, *, training_state: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    raise NotImplementedError("TODO(C5) T5.4")


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    raise NotImplementedError("TODO(C5) T5.4")
