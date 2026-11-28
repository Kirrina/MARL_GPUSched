# Contract changelog

Đổi bất kỳ field hoặc ý nghĩa nào trong `src/gpusched/contracts/` thì phải: cả nhóm duyệt → tăng `CONTRACT_VERSION`
(`contracts/version.py`) → ghi vào file này → cập nhật golden/examples trong **cùng một PR**.

## 1.1.0 — repo initial dựng lại (25/11/2026) — cả nhóm xác nhận ở task T0.1

Repo được dựng lại với package `gpusched` (khớp Cẩm nang đồng đội và báo cáo "Nội dung sơ lược").
Hợp đồng mang sang từ bản khởi tạo cũ (`marl_gpu`, 1.0.0), kèm các sửa sau khi review:

**Thay đổi ý nghĩa**
- `C_STAR_SENTINEL` từ 1.0 → **0.0**, khớp spec F13/TST08 và mục 4.2 của báo cáo (C\*ᵢ = 0 kèm `v_eligible = 0`).
  Chỉ báo thật sự là `v_eligible`; EV09 không coi sentinel là cost thật.
- `examples.example_cluster_decision(forward_count=m)` đánh dấu m cluster đã thăm trước đó cùng cluster hiện tại;
  `forward_mask` chỉ mở các cluster **chưa** thăm. Bản cũ cho phép Forward về cluster đã thăm (vi phạm MASK03).

**Bổ sung (không phá API)**
- `PlacementResult.job_id`, `PlacementResult.attempt_id` (Optional): simulator điền, Learning dùng để ghép JobTrajectory.
- `validators.check_decision_point` kiểm thêm:
  - `cluster_stats` (`v_eligible`, `n_eligible_frac`, sentinel) khớp `eligible_nodes`;
  - MASK02: `alloc_mask == eligible_nodes[current]`;
  - MASK03: chỉ Forward tới cluster có node hợp lệ;
  - `visited_flags` chỉ nhận 0/1 và đánh dấu đúng `forward_count + 1` cluster.
- `formulas.percentile_nearest_rank(values, q)`: quy ước percentile **chung** cho calibration (Q95|ΔL|) và evaluation
  (p95 waiting). Trạng thái DRAFT cho tới khi ký ở T0.1.
- `FragmentationConfig.l_scale_origin` + `require_calibrated()`.
- `RewardConfig.values_signed_off` + `require_signed_off()`: λ_M, β, b, γ_global là TUNE (spec mục 8), chưa được ký.
- `ExperimentConfig.require_ready_for_training()` gọi cả hai chốt trên. Trainer **phải** gọi hàm này; unit test thì không.
- `contracts/shared.py`: điểm vào nhanh, chỉ re-export (Cẩm nang mục 0, Bước 2).

## 1.0.0 — khởi tạo (bản `marl_gpu`, 09/11/2026)

Hợp đồng C0 (config), C1 (Workload File), C2 (DecisionPoint / SchedulingAction / PlacementResult / Terminal),
C3 (Event Log) cùng ba quyết định tích hợp:

1. **Reward ownership.** Simulator trả `PlacementResult` (cost C₍ᵢ,ₙ₎, forward_index, is_forced, initial/final cluster);
   Learning tính reward từ `RewardConfig`. `contracts/formulas.py` là cài đặt **duy nhất** của F, ΔF, L, ΔL, C.
2. **Shadow Simulator Clone.** `SimulatorAPI.clone()` + `state_fingerprint()` + `is_shadow`;
   bộ kiểm tra `contracts/clone_check.py`. Shadow dùng RNG riêng, không làm tiến RNG thật.
3. **CPU/RAM blocking diagnostic.** `formulas.cpu_ram_blocked`; Event Log có `n_g`, `n_blocked`,
   `cpu_ram_blocked_ratio` (None = N/A) trên DEFER và SELECT_CLUSTER. Không vào reward/mask/eligibility.

Bổ sung so với bản báo cáo: `DecisionPoint.eligible_nodes [K][M]` (baseline cần biết node hợp lệ toàn hệ thống ở bước
MANAGEMENT); chấp nhận xấp xỉ: obs CLUSTER đầu tiên của shadow có thể khác obs thật nếu Management k+1 chọn cluster khác.
