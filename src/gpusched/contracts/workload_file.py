"""C1 - Workload File (workload/ ghi, sim/ doc). JSON: {"header": {...}, "jobs": [...]}.

Workload duoc sinh/luu MOT LAN; moi scheduler doc cung file (I4). Hash noi dung de bat sua doi ngam.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from .version import CONTRACT_VERSION


@dataclass(frozen=True)
class JobRecord:
    job_id: int
    arrival_time: float      # giay mo phong
    gpu_req: int             # thuoc {1,2,4}
    cpu_req: int             # cores
    ram_req: int             # GiB
    duration: float          # giay; CHI Execution Manager duoc dung (khong dua vao observation)
    source_label: str = "synthetic"   # WorkloadSource: synthetic | philly | synthetic_fill


@dataclass
class WorkloadHeader:
    workload_id: str
    content_hash: str = ""
    seed: int = 0
    generator_params: Dict[str, object] = field(default_factory=dict)
    source_counts: Dict[str, int] = field(default_factory=dict)     # D4: ty le pha tron nguon
    filter_stats: Dict[str, object] = field(default_factory=dict)   # W04: so job loc/doi
    trace_time_scale: float = 1.0
    contract_version: str = CONTRACT_VERSION


def compute_content_hash(jobs: Sequence[JobRecord]) -> str:
    blob = json.dumps([asdict(j) for j in jobs], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def save_workload(path: str | Path, header: WorkloadHeader, jobs: Sequence[JobRecord]) -> None:
    header.content_hash = compute_content_hash(jobs)
    counts: Dict[str, int] = {}
    for j in jobs:
        counts[j.source_label] = counts.get(j.source_label, 0) + 1
    header.source_counts = counts
    payload = {"header": asdict(header), "jobs": [asdict(j) for j in jobs]}
    Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_workload(path: str | Path, verify_hash: bool = True) -> tuple[WorkloadHeader, List[JobRecord]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    header = WorkloadHeader(**d["header"])
    jobs = [JobRecord(**j) for j in d["jobs"]]
    if verify_hash and compute_content_hash(jobs) != header.content_hash:
        raise ValueError("Workload file bi sua: hash khong khop")
    return header, jobs
