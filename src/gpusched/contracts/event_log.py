"""C3 - Event Log (A ghi, B doc). JSON Lines, mot ban ghi moi dong, sap theo thoi gian.

Evaluator dung lai trang thai theo thoi gian tu ALLOCATE/COMPLETE (gpu_free_after cua node)
va tich phan theo thoi gian (F_eval, B4, utilization, L).
p_eval KHONG lay tu log: tinh tu chuoi arrival trong Workload File (EV03).

Quyet dinh 3: cpu_ram_blocked_ratio / n_g / n_blocked ghi tren DEFER va SELECT_CLUSTER
(moi lan controller danh gia mot job). ratio = None neu N_G = 0 (N/A).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .enums import EventType


@dataclass
class EventRecord:
    time: float
    event_type: EventType
    job_id: Optional[int] = None
    cluster: Optional[int] = None
    node: Optional[int] = None
    gpu_free_after: Optional[int] = None                 # ALLOCATE/COMPLETE: GPU trong cua node sau su kien
    queue_len: Optional[int] = None
    queue_len_by_gpu: Optional[Tuple[int, ...]] = None   # theo thu tu gpu_demands (1,2,4)
    defer_count: Optional[int] = None
    forward_index: Optional[int] = None
    is_forced: Optional[bool] = None
    initial_cluster: Optional[int] = None
    placement_cost: Optional[float] = None               # ALLOCATE (chan doan, khong phai reward)
    n_g: Optional[int] = None                            # Quyet dinh 3
    n_blocked: Optional[int] = None
    cpu_ram_blocked_ratio: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return json.dumps(d)

    @classmethod
    def from_json(cls, line: str) -> "EventRecord":
        d = json.loads(line)
        d["event_type"] = EventType(d["event_type"])
        if d.get("queue_len_by_gpu") is not None:
            d["queue_len_by_gpu"] = tuple(d["queue_len_by_gpu"])
        return cls(**d)


class EventLogWriter:
    """Shadow simulator (clone) KHONG duoc ghi log: dung NullEventLog."""

    def __init__(self, path: str | Path, mode: str = "w"):
        self._f = open(path, mode, encoding="utf-8")

    def write(self, rec: EventRecord) -> None:
        self._f.write(rec.to_json() + "\n")

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "EventLogWriter":
        return self

    def __exit__(self, *a: object) -> None:
        self.close()


class NullEventLog:
    def write(self, rec: EventRecord) -> None:  # noqa: D401
        return None

    def close(self) -> None:
        return None


class InMemoryEventLog:
    def __init__(self) -> None:
        self.records: List[EventRecord] = []

    def write(self, rec: EventRecord) -> None:
        self.records.append(rec)

    def close(self) -> None:
        return None


def read_event_log(path: str | Path) -> Iterator[EventRecord]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield EventRecord.from_json(line)
