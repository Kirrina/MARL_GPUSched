"""Cum 6 - T6.1 | Microsoft Philly -> C1 | Cam nang: phieu B1.2 | Spec: W02, W03, W05, D4 | Test: TST18 (Philly)

TODO(C6):
  [x] inspect_trace_schema(raw_path): liet ke truong THAT, so ban ghi, timestamp thieu, phan bo GPU va node.
  [ ] preprocess_philly: CHI GIU successful, mot attempt, single-node, GPU demand DUNG {1,2,4}, end > start.
      Job > 4 GPU, GPU = 3, GPU phan so => LOAI, KHONG clamp. Ghi filter_stats theo tung ly do.
  [ ] arrival = (submit - min_submit) / trace_time_scale (chi scale arrival); duration = end - start GIU NGUYEN.
  [ ] CPU/RAM sinh theo cpu_ram.py (ghi ro la gia dinh). Thieu job -> synthetic_fill (nhan "fill", duration 3s),
      bao cao ty le pha tron. Khong claim ket qua Philly truoc khi D4 co evidence.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from ..contracts.config import ExperimentConfig
from ..contracts.seeds import derive_seed
from ..contracts.workload_file import JobRecord, WorkloadHeader
from .cpu_ram import sample_cpu_ram
from .synthetic import generate_synthetic


def _iter_json_array(path: Path, *, chunk_size: int = 64 * 1024) -> Iterator[object]:
    """Read a top-level JSON array one item at a time to limit peak memory."""
    decoder = json.JSONDecoder()

    with path.open("r", encoding="utf-8-sig") as stream:
        buffer = ""
        pos = 0
        eof = False

        def fill() -> bool:
            nonlocal buffer, pos, eof
            if eof:
                return False
            if pos:
                buffer = buffer[pos:]
                pos = 0
            chunk = stream.read(chunk_size)
            if not chunk:
                eof = True
                return False
            buffer += chunk
            return True

        def next_nonspace() -> str | None:
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if pos < len(buffer):
                    return buffer[pos]
                if not fill():
                    return None

        if next_nonspace() is None:
            raise ValueError(f"Tệp JSON rỗng: {path}")
        if buffer[pos] != "[":
            raise ValueError("cluster_job_log cần là JSON array ở cấp cao nhất")
        pos += 1

        first = True
        while True:
            marker = next_nonspace()
            if marker is None:
                raise ValueError("JSON array chưa đóng: thiếu ']' ở cuối tệp")
            if marker == "]":
                if not first:
                    raise ValueError("JSON array có dấu phẩy thừa trước ']' ")
                pos += 1
                if next_nonspace() is not None:
                    raise ValueError("Có dữ liệu thừa sau JSON array")
                return

            while True:
                try:
                    item, end = decoder.raw_decode(buffer, pos)
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError(f"JSON record không hợp lệ gần vị trí {pos}: {exc}") from exc
                    if not fill():
                        continue

            yield item
            pos = end
            marker = next_nonspace()
            if marker == ",":
                pos += 1
                first = False
            elif marker == "]":
                pos += 1
                if next_nonspace() is not None:
                    raise ValueError("Có dữ liệu thừa sau JSON array")
                return
            else:
                raise ValueError("Mỗi record trong JSON array phải được ngăn bằng dấu phẩy")


def inspect_trace_schema(raw_path: str | Path) -> Dict[str, object]:
    """Report observed structure and basic field distributions in a Philly job log.

    The source's ``cluster_job_log`` is a JSON array. Records are streamed so
    schema inspection does not need to keep the full trace in memory.
    """
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy trace file: {path}")

    job_fields: set[str] = set()
    attempt_fields: set[str] = set()
    detail_fields: set[str] = set()
    missing_timestamps = Counter()
    gpu_per_attempt = Counter()
    nodes_per_attempt = Counter()
    record_count = 0
    attempt_count = 0
    attempts_without_gpu_data = 0
    attempts_without_node_data = 0

    def record_field_names(value: object, destination: set[str]) -> None:
        if isinstance(value, dict):
            destination.update(str(key) for key in value)

    for record in _iter_json_array(path):
        record_count += 1
        if not isinstance(record, dict):
            continue

        record_field_names(record, job_fields)
        if "submitted_time" not in record or record["submitted_time"] in (None, ""):
            missing_timestamps["submitted_time"] += 1

        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            continue

        for attempt in attempts:
            attempt_count += 1
            record_field_names(attempt, attempt_fields)
            if not isinstance(attempt, dict):
                missing_timestamps["start_time"] += 1
                missing_timestamps["end_time"] += 1
                attempts_without_gpu_data += 1
                attempts_without_node_data += 1
                continue

            for timestamp in ("start_time", "end_time"):
                if timestamp not in attempt or attempt[timestamp] in (None, ""):
                    missing_timestamps[timestamp] += 1

            detail = attempt.get("detail")
            if not isinstance(detail, list):
                attempts_without_gpu_data += 1
                attempts_without_node_data += 1
                continue

            gpu_count = 0
            gpu_data_valid = True
            node_ids = set()
            for allocation in detail:
                record_field_names(allocation, detail_fields)
                if not isinstance(allocation, dict):
                    gpu_data_valid = False
                    continue

                gpus = allocation.get("gpus")
                if isinstance(gpus, list):
                    gpu_count += len(gpus)
                else:
                    gpu_data_valid = False

                node_id = allocation.get("ip")
                if node_id not in (None, ""):
                    node_ids.add(str(node_id))

            if gpu_data_valid:
                gpu_per_attempt[gpu_count] += 1
            else:
                attempts_without_gpu_data += 1
            if node_ids:
                nodes_per_attempt[len(node_ids)] += 1
            else:
                attempts_without_node_data += 1

    return {
        "path": str(path),
        "format": "json_array",
        "record_count": record_count,
        "attempt_count": attempt_count,
        "observed_fields": {
            "job": sorted(job_fields),
            "attempt": sorted(attempt_fields),
            "detail": sorted(detail_fields),
        },
        "missing_timestamps": dict(sorted(missing_timestamps.items())),
        "gpu_count_per_attempt": dict(sorted(gpu_per_attempt.items())),
        "nodes_per_attempt": dict(sorted(nodes_per_attempt.items())),
        "attempts_without_gpu_data": attempts_without_gpu_data,
        "attempts_without_node_data": attempts_without_node_data,
    }


def preprocess_philly(raw_path: str | Path, cfg: ExperimentConfig, *, seed: int, n_jobs: int,
                      workload_id: str) -> Tuple[WorkloadHeader, List[JobRecord]]:
    """Convert the Philly cluster_job_log JSON array into C1 workload jobs.

    CPU/RAM are sampled assumptions because they are not per-job fields in this
    trace. If filtering leaves fewer than ``n_jobs``, the deficit is generated
    with the project's synthetic workload generator and labeled synthetic_fill.
    """
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy trace file: {path}")
    if n_jobs < 0:
        raise ValueError("n_jobs phải >= 0")

    time_scale = cfg.workload.trace_time_scale
    rejected = Counter()
    total_records = 0
    accepted = []

    def reject(reason: str) -> None:
        rejected[reason] += 1

    def parse_timestamp(value: object) -> datetime:
        if not isinstance(value, str):
            raise ValueError("timestamp không phải chuỗi")
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")

    for raw_index, record in enumerate(_iter_json_array(path)):
        total_records += 1
        if not isinstance(record, dict):
            reject("invalid_job_record")
            continue
        if record.get("status") != "Pass":
            reject("not_successful")
            continue

        attempts = record.get("attempts")
        if not isinstance(attempts, list) or len(attempts) != 1:
            reject("attempt_count_not_one")
            continue
        attempt = attempts[0]
        if not isinstance(attempt, dict):
            reject("invalid_attempt")
            continue

        detail = attempt.get("detail")
        if not isinstance(detail, list) or not detail or any(not isinstance(item, dict) for item in detail):
            reject("invalid_node_detail")
            continue
        node_ids = {str(item.get("ip")) for item in detail if item.get("ip") not in (None, "")}
        if len(node_ids) != 1 or any(item.get("ip") in (None, "") for item in detail):
            reject("not_single_node")
            continue

        gpu_lists = [item.get("gpus") for item in detail]
        if any(not isinstance(gpu_list, list) for gpu_list in gpu_lists):
            reject("invalid_gpu_detail")
            continue
        gpu_req = sum(len(gpu_list) for gpu_list in gpu_lists)
        if gpu_req not in (1, 2, 4):
            reject("gpu_demand_not_in_1_2_4")
            continue

        try:
            submit_time = parse_timestamp(record.get("submitted_time"))
            start_time = parse_timestamp(attempt.get("start_time"))
            end_time = parse_timestamp(attempt.get("end_time"))
        except ValueError:
            reject("missing_or_invalid_timestamp")
            continue

        duration = (end_time - start_time).total_seconds()
        if duration <= 0:
            reject("end_not_after_start")
            continue

        accepted.append((raw_index, submit_time, gpu_req, duration))

    min_submit = min((item[1] for item in accepted), default=None)
    cpu_ram = sample_cpu_ram(cfg.workload, len(accepted), seed)
    philly_jobs = []
    for (raw_index, submit_time, gpu_req, duration), (cpu_req, ram_req) in zip(accepted, cpu_ram):
        philly_jobs.append(
            JobRecord(
                job_id=raw_index,
                arrival_time=(submit_time - min_submit).total_seconds() / time_scale,
                gpu_req=gpu_req,
                cpu_req=cpu_req,
                ram_req=ram_req,
                duration=duration,
                source_label="philly",
            )
        )

    fill_count = max(0, n_jobs - len(philly_jobs))
    fill_jobs = []
    if fill_count:
        _, generated_fill = generate_synthetic(
            cfg,
            n_jobs=fill_count,
            offered_load=cfg.workload.default_offered_load,
            seed=derive_seed(seed, "fill"),
            workload_id=workload_id,
        )
        fill_jobs = [replace(job, source_label="synthetic_fill") for job in generated_fill]

    combined = sorted([*philly_jobs, *fill_jobs], key=lambda job: job.arrival_time)
    jobs = [replace(job, job_id=job_id) for job_id, job in enumerate(combined)]

    source_counts = Counter(job.source_label for job in jobs)
    filter_stats = {
        "input_jobs": total_records,
        "accepted_philly": len(philly_jobs),
        "rejected_total": sum(rejected.values()),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "synthetic_fill_added": fill_count,
    }
    header = WorkloadHeader(
        workload_id=workload_id,
        seed=seed,
        generator_params={
            "trace_time_scale": time_scale,
            "min_submit": min_submit.strftime("%Y-%m-%d %H:%M:%S") if min_submit else None,
            "synthetic_fill_offered_load": cfg.workload.default_offered_load if fill_count else None,
            "cpu_ram_assumption": "sampled independently from GPU using configured discrete choices",
        },
        source_counts=dict(sorted(source_counts.items())),
        filter_stats=filter_stats,
        trace_time_scale=time_scale,
    )
    return header, jobs
