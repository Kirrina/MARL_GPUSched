# Cụm 1 — Mô hình tài nguyên, event heap, workload synthetic, reward

**Mục tiêu:** có những viên gạch thuần (không cần simulator đầy đủ): tài nguyên bảo toàn, thứ tự sự kiện đúng,
workload C1 tái lập được, reward tính đúng từ facts.
**Phụ thuộc:** Cụm 0 đã qua cổng. Bốn task độc lập với nhau, riêng T1.2 dùng `ResourceModel` của T1.1:
có thể viết song song bằng một stub nhỏ, rồi chạy test thật sau khi T1.1 xong.

---

## T1.1 — `sim/models.py`: mô hình tài nguyên (~3 ngày) · Cẩm nang A1

**Test:** `tests/sim/test_models.py` (TST01, TST02, TST11-đv).

| Hàm | Input | Output / side effect |
|---|---|---|
| `ResourceModel(env)` | `EnvironmentConfig` | K×M node trống |
| `allocate(job, k, n)` | `Job`, chỉ số node | Trừ GPU/CPU/RAM, ghi chủ sở hữu; lỗi thì `ValueError` **trước khi** đổi bất cứ gì |
| `release(job_id)` | id | Cộng lại đúng một lần; release hai lần thì `ValueError`; trả `(k, n)` |
| `check_invariants()` | — | Raise nếu `free ∉ [0, cap]` hoặc `free + Σdemand ≠ cap` |
| `eligible_nodes(job)` | `Job` | `[K][M]` bool, đủ **cả** GPU + CPU + RAM (D03) |
| `can_ever_fit(job)` | `Job` | So với **capacity** của node trống (Q06) |
| `nodes_free()`, `cluster_utilization()` | — | Đầu vào cho `formulas.cpu_ram_blocked`, L/ΔL |

**Ví dụ kiểm tay:** node (4, 16, 64); J1 (2, 4, 8) → còn (2, 12, 56); J2 (4, 1, 4) thất bại, state **vẫn** (2, 12, 56);
release J1 → (4, 16, 64).
**Bẫy:** đừng clamp âm thầm; dùng list/dict thuần để Cụm 3 `deepcopy` được.

---

## T1.2 — `sim/events.py`: event heap + Execution Manager (~2 ngày) · Cẩm nang A2 (phần heap)

**Test:** `tests/sim/test_events.py` (TST12 mức đơn vị).

**Việc phải làm**
- `ScheduledEvent` sắp theo `(time, priority, seq)`: COMPLETE (0) trước ARRIVAL (1); `seq` tăng đơn điệu.
- `EventQueue.push / peek_time / pop_batch`: `pop_batch` lấy **toàn bộ** event của timestamp nhỏ nhất.
- `ExecutionManager.start(job, k, n, now)`: gọi `allocate` rồi đẩy COMPLETE tại `now + job.duration`. Trả về thời điểm đó.
- `ExecutionManager.finish(event)`: release đúng một lần, trả `(k, n, gpu_free_after)` để ghi C3.

**Ví dụ:** t = 10 có hai COMPLETE và một ARRIVAL → `pop_batch` trả [COMPLETE, COMPLETE, ARRIVAL].
**Bẫy:** `duration` chỉ được dùng ở đây (D07).

---

## T1.3 — `workload/`: synthetic, CPU/RAM, CLI (~3 ngày) · Cẩm nang B1.1

**File:** `workload/synthetic.py`, `workload/cpu_ram.py`, `workload/build.py`.
**Test:** `tests/workload/test_synthetic.py` (W06, D3, TST18-syn).

**Việc phải làm**
- `λ = WorkloadConfig.arrival_rate(offered_load, env.total_gpus)`; inter-arrival ~ Exp(λ) với `make_rng(seed, "interarrival")`;
  GPU ~ `gpu_demand_probs` với `make_rng(seed, "gpu_demand")`.
- `sample_cpu_ram`: CPU đều trên {1,2,4,8}, RAM đều trên {4,8,16,32}, nhãn RNG `"cpu"`, `"ram"`. Đổi seed CPU không được làm đổi arrival.
- `duration = 3.0`; `source_label = "synthetic"`; `job_id` 0..N−1 theo arrival; header ghi `generator_params`.
- CLI `python -m gpusched.workload.build ...` → `save_workload` sau khi qua `check_workload_jobs`.

**Ví dụ:** GPU chia đều → E[G·T] = 7; 48 GPU, offered load 65% → λ ≈ 4.457 job/s.
**Xong khi:** test xanh và đã tạo `workloads/syn_{040,065,085}_s0.json` (file bị gitignore, chỉ ghi lệnh tạo vào PROGRESS).

---

## T1.4 — `learning/rewards.py`: reward từ facts (~1 ngày) · Cẩm nang B3a

**Test:** `tests/learning/test_rewards.py` (QD1).

| Hàm | Công thức |
|---|---|
| `management_reward(r, cfg)` | −C_final − λ_M·1(final ≠ initial); chỉ áp cho kết quả ALLOCATE |
| `cluster_allocate_reward(r)` | −placement_cost |
| `cluster_forward_reward(r, cfg)` | forced: −β(b^(m−1) − 1); proactive: −β·b^(m−1); m = `forward_index` |
| `requeue_penalty(cfg, management)` | −ρ hoặc −ρ_M (dormant V1) |

**Ví dụ (A.11):** C = 0.2, init 0, final 1, λ_M = 0.1 → R_M = −0.3, R_C = −0.2. Với β = 0.05, b = 2:
forced m=1 → 0; proactive m=2 → −0.1.
**Bẫy:** không tính lại F/L/C ở đây; sai loại `PlacementResult` thì `ValueError`.
