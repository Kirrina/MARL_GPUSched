# Các điểm cần ký (task T0.1, Cụm 0)

Mỗi mục: đọc hiện trạng → đồng ý hoặc đổi (đổi thì làm theo `CONTRIBUTING.md` mục 3) → ghi `ĐÃ KÝ` kèm tên và ngày.
Mục 1–8 phải ký để qua cổng Cụm 0. Mục 9 ký trước khi bắt đầu Cụm 5.

| # | Chủ đề | Hiện trạng trong code | Trạng thái | Ký (tên, ngày) |
|---|---|---|---|---|
| 1 | Layout C2: `job_features [3]`, `node_features [K][M][4]`, `cluster_stats [K][10]` cùng thứ tự và chuẩn hoá | `decision.NODE_FEATURE_NAMES`, `cluster_stats_names` | Chưa ký | |
| 2 | Sentinel C\* = 0 kèm `v_eligible` = 0 | `decision.C_STAR_SENTINEL = 0.0` | Chưa ký | |
| 3 | Thứ tự logits Cluster Actor `[M allocate ‖ K forward]` | Đề xuất (chưa có trong code) | Chưa ký | |
| 4 | Action sai mask → `PlacementResult(INVALID)`, không đổi state; runner raise | `enums.PlacementStatus`, `runner.InvalidActionError` | Chưa ký | |
| 5 | Nhãn sub-seed: gpu_demand, interarrival, cpu, ram, duration, fill | `seeds.STANDARD_LABELS` | Chưa ký | |
| 6 | Percentile nearest-rank (ceil(q·n), đếm từ 1) | `formulas.percentile_nearest_rank` (DRAFT) | Chưa ký | |
| 7 | Tên trường C1/C3 và việc ghi QD3 trên DEFER + SELECT_CLUSTER | `workload_file.py`, `event_log.py` | Chưa ký | |
| 8 | Cấu hình môi trường 3×4×4 GPU, 16 CPU, 64 GiB; K ≥ 2 (không cần quy ước q_j cho K = 1) | `EnvironmentConfig` | Chưa ký | |
| 9 | Hệ số reward/training: λ_M = 0.5, β = 0.05, b = 2, γ_global = 0.97, lr, entropy, clip, batch 128, n-step 16 | `RewardConfig`, `TrainingConfig` (TUNE, `values_signed_off = false`) | Chưa ký — trước Cụm 5 | |
