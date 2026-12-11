"""Cum 1 - T1.3 | Bo sinh CPU/RAM (D3) | Cam nang: phieu B1.1
CPU ~ deu roi rac {1,2,4,8}; RAM ~ deu roi rac {4,8,16,32} GiB; DOC LAP voi GPU; RNG nhan "cpu"/"ram".
Day la gia dinh mo phong - bao cao phai ghi ro (ke ca khi gan cho job Philly).
"""
from __future__ import annotations

from typing import List, Tuple

from ..contracts.seeds import make_rng
from ..contracts.config import WorkloadConfig


def sample_cpu_ram(wl: WorkloadConfig, n: int, seed: int) -> List[Tuple[int, int]]:
    cpu_rng = make_rng(seed, "cpu")
    ram_rng = make_rng(seed, "ram")

    samples: List[Tuple[int, int]] = []
    for _ in range(n):
        cpu = cpu_rng.choice(wl.cpu_choices)
        ram = ram_rng.choice(wl.ram_gib_choices)
        samples.append((cpu, ram))

    return samples
