"""I4 - Sub-stream ngau nhien on dinh, suy ra tu mot seed goc + nhan.

Vi du: rng = make_rng(cfg.seeds.workload_seed, "cpu")   # bo sinh CPU (D3)
Nhan chuan: "gpu_demand", "interarrival", "cpu", "ram", "duration", "fill".
Dung stdlib random de contracts/ khong phu thuoc numpy.
"""
from __future__ import annotations

import hashlib
import random

STANDARD_LABELS = ("gpu_demand", "interarrival", "cpu", "ram", "duration", "fill")


def derive_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def make_rng(base_seed: int, label: str) -> random.Random:
    return random.Random(derive_seed(base_seed, label))
