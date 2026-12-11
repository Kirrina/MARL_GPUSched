# Cụm 4 — Baseline, chạy baseline, evaluator (IC1)

**Mục tiêu:** bốn baseline chạy trên simulator thật và sinh Event Log; evaluator đọc C1 + C3 ra bảng metric
công bằng; mạng neural forward được trên DecisionPoint thật.
**Phụ thuộc:** Cụm 3. T4.3 có thể bắt đầu ngay trên FakeEventLog (Cụm 0).

---

## T4.1 — `baselines/policies.py`: 4 baseline (~2 ngày) · Cẩm nang A5

**Test:** `tests/baselines/test_policies.py` (D2, TST16).
**Đã có:** `baselines/base.py`, adapter hai bước SELECT_CLUSTER → ALLOCATE (không Forward). Chỉ cần viết `choose_placement`.

| Baseline | Quy tắc | Bẫy |
|---|---|---|
| RandomValid | Chọn đều từ `eligible_list(d)` bằng `self.rng` (`baseline_seed`) | Không random vào cluster không eligible rồi Forward |
| FirstFit | Phần tử đầu của `eligible_list(d)` | Thứ tự (cluster_id, node_id) tăng |
| BestFit | min(gpu_free − gpu_req); hoà thì (cluster_id, node_id) nhỏ nhất | `free_raw` / `job_raw` đã giải chuẩn hoá |
| RoundRobinBestFit | Từ con trỏ, bỏ cluster không eligible, BestFit trong cluster hợp lệ đầu tiên | Cập nhật con trỏ **một lần** trong `choose_placement` |

---

## T4.2 — `experiments/run_baselines.py` (~0.5 ngày)

**Việc phải làm:** với mỗi tổ hợp (workload, baseline, seed): tạo `EventSimulator` **mới** + `EventLogWriter` riêng
→ `contracts.runner.run_episode`. Lưu kèm `config_hash`, workload hash, seed, `CONTRACT_VERSION`.

---

## T4.3 — `eval/metrics.py` + `evaluator.py` (~4.5 ngày) · Cẩm nang B4

**Test:** `tests/eval/test_metrics.py` (TST17, QD3, IC1 trên FakeEventLog).

**Việc phải làm**
- `p_eval_series(jobs, frag)`: EMA chỉ theo **arrival của C1**, nên giống hệt nhau giữa các scheduler. Không đọc queue
  hay p̃ của scheduler nào, và không đưa ngược vào policy.
- `reconstruct_gpu_free`: dựng `gpu_free` từng node theo thời gian từ ALLOCATE/COMPLETE.
- `time_average`: tích phân theo **khoảng thời gian** giữa các timestamp, không lấy trung bình theo số event.
- Metric: F_eval, B4, utilization (toàn cụm và từng cluster), L, waiting mean/p95 (`percentile_nearest_rank`),
  riêng job 4 GPU, makespan, completed, unschedulable, defer, forward forced/proactive, tỉ lệ initial == final
  (với baseline ghi N/A).
- `aggregate_blocking`: chỉ số chính là pooled Σn_blocked / Σn_g trên các bản ghi có n_g > 0; n_g = 0 thì N/A.
- `evaluate_run(workload, log, cfg)`: kiểm hash C1 rồi trả dict (giá trị hữu hạn, hoặc None = N/A).

**Xong khi:** trên FakeEventLog ra đúng `expected_metrics` tính tay của T0.4; p_eval của hai log khác scheduler
(cùng C1) giống hệt nhau.

---

## T4.4 — IC1: mạng trên DecisionPoint thật (~1 ngày)

**Test:** `tests/integration/test_ic1.py`.
**Việc phải làm:** chạy EventSimulator với một scheduler bọc mạng của T2.4 (argmax), kiểm shape và mask trên DecisionPoint
**thật**; log của 4 baseline (T4.2) đọc được bằng `evaluate_run`.
