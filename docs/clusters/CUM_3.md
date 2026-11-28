# Cụm 3 — Attempt, EventSimulator, clone, rollout

**Mục tiêu:** ghép các viên gạch thành `EventSimulator` chạy hết một episode qua hợp đồng C2; phía Learning
thu được rollout đúng từ FakeEnvironment.
**Phụ thuộc:** Cụm 1, Cụm 2. T3.3 cần T3.2 có `reset` và vòng chạy cơ bản (có thể bắt đầu từ checklist clone).
T3.4 chỉ cần FakeEnvironment và T1.4.

---

## T3.1 — `sim/attempt.py`: state machine của một attempt (~2 ngày) · Cẩm nang A3 (attempt)

**Test:** `tests/sim/test_attempt.py` (TST05, TST06, TST19, INVALID).

**Việc phải làm**
- `apply(state, decision, action, placement_cost)`:
  - SELECT_CLUSTER(k): initial = current = k, visited = {k}, forward_count = 0;
  - FORWARD(j): forward_count += 1 (n tính từ 1); `is_forced` = cluster hiện tại không có node hợp lệ; visited += j;
  - ALLOCATE(n): facts `placement_cost`, `final_cluster/node`, `initial_cluster`, `attempt_closed = True`, `job_id`, `attempt_id`.
- Kiểm bằng `contracts.validators.check_action`; sai thì `INVALID` và **không đổi** state.
- Đường requeue an toàn (RWD05): viết code, rồi test rằng nó không bao giờ được kích hoạt.

**Ví dụ (A.3):** K=3, chọn cluster 0 không có node hợp lệ → `alloc_mask` toàn False, `forward_mask` = (F, T, T);
sau FORWARD(1), visited = (T, T, F) và chỉ còn Forward được tới 2.

---

## T3.2 — `sim/simulator.py`: vòng điều khiển + Event Log (~3 ngày) · Cẩm nang A2, A3

**Test:** `tests/sim/test_simulator.py` (TST03, TST12, EPISODE).

**Việc phải làm**
- `reset`: JobRecord → Job; dựng `ResourceModel`, `EventQueue` (ARRIVAL), `QueueController`, `CostFeatureCalculator`; clock = 0.
- `run_until_next_decision`, tại mỗi timestamp: mọi COMPLETE → mọi ARRIVAL (EMA chỉ cập nhật ở đây) → **một** sweep.
  - Gate False → `report(INELIGIBLE)`, không sinh DecisionPoint;
  - Gate True → mở attempt, snapshot p̃, trả DecisionPoint MANAGEMENT;
  - hết event và queue rỗng (hoặc chỉ còn UNSCHEDULABLE) → `Terminal`.
- `apply_action`: uỷ quyền cho `attempt.apply`; ALLOCATE hợp lệ → `ExecutionManager.start`, rồi tiếp tục sweep đang dở.
- Ghi C3 đủ các loại: ARRIVAL, DEFER, PRIORITY_LOCK_ON/OFF, UNSCHEDULABLE, SELECT_CLUSTER, FORWARD, ALLOCATE, COMPLETE.
  ALLOCATE/COMPLETE kèm `gpu_free_after`; DEFER/SELECT_CLUSTER kèm `n_g`, `n_blocked`, ratio.

**Xong khi:** một scheduler FirstFit đơn giản viết trong test chạy hết `syn_065_s0` tới Terminal, `check_invariants` giữ
sau mọi bước, mọi DecisionPoint qua `check_decision_point`.

---

## T3.3 — `clone()` + `state_fingerprint()` (~1.5 ngày) · Cẩm nang A2 (clone)

**Test:** `tests/sim/test_simulator.py` (TST21, TST22).

**Việc phải làm**
- `clone()`: deepcopy toàn bộ trạng thái (tài nguyên, heap + seq, queue + con trỏ snapshot + lock, EMA/p̃, attempt, clock, RNG);
  bản clone có `is_shadow = True` và dùng `NullEventLog`.
- `state_fingerprint()`: sha256 ổn định của trạng thái mô phỏng (không gồm log).
- `check_clone_contract(lambda: EventSimulator(cfg), FirstFitStub, jobs) == []`.

**Bẫy:** `copy.copy` nông với dict/deque/heap; RNG dùng chung giữa sim thật và shadow.

---

## T3.4 — `learning/rollout.py`: buffer, JobTrajectory, n-step (~3 ngày) · Cẩm nang B3b

**Test:** `tests/learning/test_rollout.py` (TST13, TST14), chạy trên FakeEnvironment.

**Việc phải làm**
- Ghép theo `attempt_id`: 1 Management step + các Cluster step. Chỉ **đóng** trajectory sau ALLOCATE, lúc đó mới điền R_M
  (dùng `rewards.py` của T1.4).
- `ManagementRollout`: 1 transition mỗi attempt. `ClusterRollout`: 1..K transition mỗi attempt.
  Batch đếm bằng attempt hoàn chỉnh; `clear()` sau update; không replay.
- `discount_to_next`: Forward → bước kế của cùng job dùng 1.0; sang job khác dùng γ_global.
- `n_step_targets`: theo công thức TR08; cắt tại `done`; terminal → bootstrap 0; ranh giới batch **không** phải terminal.

**Ví dụ (TST13):** Management → FWD → ALLOCATE → Management kế tiếp ⇒ đúng 1 transition M và 2 transition C.
