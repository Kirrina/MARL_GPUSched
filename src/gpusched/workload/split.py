from __future__ import annotations

def split_jobs_by_time(jobs, ratios=(0.70, 0.15, 0.15)):
    if not jobs:
        raise ValueError("Không thể chia workload rỗng")
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError("Cần ba tỷ lệ dương: train, validation, test")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Tổng tỷ lệ split phải bằng 1")

    ordered = sorted(jobs, key=lambda job: (job.arrival_time, job.job_id))
    start = ordered[0].arrival_time
    end = ordered[-1].arrival_time
    if end <= start:
        raise ValueError("Cần khoảng arrival_time dài hơn 0 để chia theo thời gian")

    train_end = start + (end - start) * ratios[0]
    val_end = start + (end - start) * (ratios[0] + ratios[1])

    splits = {
        "train": [job for job in ordered if job.arrival_time < train_end],
        "validation": [
            job for job in ordered
            if train_end <= job.arrival_time < val_end
        ],
        "test": [job for job in ordered if job.arrival_time >= val_end],
    }
    if any(not split for split in splits.values()):
        raise ValueError("Có split rỗng; cần xem lại khoảng thời gian hoặc tỷ lệ")

    return splits