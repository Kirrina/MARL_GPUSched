"""Cum 5 - T5.2 | Shadow Simulator Clone Bootstrap (Quyet dinh 2) | Cam nang: phieu B3c | Spec: TR05, TR06 | Test: TST14, QD2

Tai ranh gioi batch (policy version k, da xong tron cac attempt):
  1. shadow = sim.clone(); luu/clone RNG sampling cua Learning (khong lam tien RNG that).
  2. Shadow chay toi MANAGEMENT ke tiep => V_M (critic k); terminal truoc => 0.
  3. Ap action policy k (TrainingConfig.shadow_action_mode) CHI tren shadow => CLUSTER dau tien => V_C; terminal => 0.
  4. Huy shadow; khong sinh transition; khong ghi log. Sau do moi update -> k+1.
TODO(C5):
  [ ] bootstrap_values(...) theo 4 buoc tren.
  [ ] Test: state_fingerprint sim that va trang thai RNG truoc/sau byte-equal; terminal -> 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BootstrapValues:
    management: Optional[float]
    cluster: Optional[float]


def bootstrap_values(sim, policies, cfg, rng) -> BootstrapValues:
    raise NotImplementedError("TODO(C5) T5.2")
