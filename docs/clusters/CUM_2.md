# Cụm 2 — Cost/feature, DecisionPoint, Gate + queue, mạng neural

**Mục tiêu:** phía Environment dựng được DecisionPoint đúng golden từ trạng thái tài nguyên, và quyết định được
job nào sẽ tới lượt; phía Learning có mạng chạy trên FakeEnvironment.
**Phụ thuộc:** Cụm 1 (`ResourceModel`). T2.4 chỉ cần FakeEnvironment (Cụm 0).

---

## T2.1 — `sim/cost.py`: CostFeatureCalculator (~3 ngày) · Cẩm nang A4.1

**Test:** `tests/sim/test_cost.py` (TST07, TST08, QD3).

**Việc phải làm**
- EMA `p`: khởi tạo `p_init`; `on_arrival(gpu_req)` chỉ gọi cho job **mới** đến.
- `snapshot_p_tilde(queue_gpu_reqs)`: p^Q lấy từ queue, **bỏ** job đang xét; queue rỗng thì p̃ = p. Chụp một lần mỗi attempt.
- `candidate_costs`: `{(k, n): (ΔF̂, ΔL̂, C)}` chỉ cho node eligible. Tính "after" trên **bản sao** utilization,
  không động vào model. Dùng `formulas.delta_f_hat`, `delta_l`, `delta_l_hat`, `placement_cost`.
- `cluster_best_cost`: rỗng → `(C_STAR_SENTINEL = 0.0, False)`.
- `cluster_stats`: `[h0..h4/M, u, F_norm, n_eligible/M, C*, v_eligible]` (thứ tự trong `decision.cluster_stats_names`).
- `blocking`: `formulas.cpu_ram_blocked` trên `model.nodes_free()`. Chỉ để ghi log, không ảnh hưởng mask.

**Ví dụ (B.2):** p̃ = (0.1, 0.1, 0.8): F_max = 2.4; 2 GPU vào node trống → ΔF̂ = +2/3; 1 GPU vào node còn 3 → −1/3.

---

## T2.2 — `sim/observations.py`: DecisionPoint C2 (~2 ngày) · Cẩm nang A4.2

**Test:** `tests/sim/test_observations.py` (TST04, GOLDEN).

**Việc phải làm**
- `build_management`: `management_mask = [True]*K` (MASK01, **không** mask cluster thiếu chỗ cục bộ); `eligible_nodes [K][M]`.
- `build_cluster`: `q_j = forward_count/(K−1)`; `visited_flags` (khác `v_eligible`!); `alloc_mask = eligible_nodes[current]`;
  `alloc_delta_f` = ΔF̂, bằng 0 ở node không hợp lệ; `forward_mask` = khác current, chưa thăm, có node hợp lệ.
- Mọi output qua `check_decision_point`. Trạng thái trống phải khớp `contracts.examples` (s01) và golden F1–F6 của T0.2.

**Bẫy:** không đưa duration vào; không cache stale. Đừng tính lại p̃ sau SELECT_CLUSTER.

---

## T2.3 — `sim/queue.py`: Gate + QueueController (~3 ngày) · Cẩm nang A3 (queue)

**Test:** `tests/sim/test_queue.py` (TST03-đv, TST09, TST10, TST11).

**Việc phải làm** (theo pseudocode spec mục 5.1)
- `ManagementGate.globally_eligible`, `impossible_even_when_empty`.
- `begin_sweep()` chụp snapshot; `next_job()` trả job kế tiếp. Mỗi job tối đa **một** lần mỗi sweep; job bị khoá luôn được xét đầu.
- `report(job_id, outcome, now)`:
  - INELIGIBLE với |Q| > 1 → tail requeue, `defer_count += 1`;
  - INELIGIBLE với |Q| = 1 → giữ và dừng sweep (không defer giả);
  - `defer_count >= max_defer` → PRIORITY_LOCK ở đầu hàng, dừng sweep;
  - job đang khoá vẫn INELIGIBLE → dừng sweep, không requeue, không cho job sau vượt.

  Hàm trả về các `EventRecord` (DEFER, PRIORITY_LOCK_ON/OFF, UNSCHEDULABLE) kèm `queue_len`, `queue_len_by_gpu`.
- `waiting_gpu_reqs(exclude)` làm đầu vào p^Q.

**Ví dụ (B.3):** queue [A, B, C] tại t = 5, A cần 4 GPU nhưng không node nào đủ → A xuống đuôi (defer = 1), B và C được xét.
Lần thứ 5 → A khoá đầu hàng. Queue chỉ có A thì không được tăng defer 5 lần trong cùng một timestamp.

---

## T2.4 — `learning/networks.py` + `masking.py` (~6 ngày) · Cẩm nang B2

**Cài đặt:** `pip install -e ".[dev,learning]"` (torch). Import torch **trong hàm**, không ở đầu module.
**Test:** `tests/learning/test_networks.py` (TST15) — dùng `pytest.importorskip("torch")`.

**Việc phải làm**
- 4 NodeEncoder độc lập E_M^A, E_M^V, E_C^A, E_C^V; g_i = [MEAN ‖ MAX ‖ cluster_stats_i].
- ManagementActor → K logits (không mask theo eligibility cục bộ); ManagementCritic → V_M.
- SharedClusterActor → `[M alloc ‖ K forward]` logits; node score dùng `alloc_delta_f`. Một bộ trọng số cho mọi cluster.
  SharedClusterCritic có `q_j`, `visited`, p̃ (CTDE, không duration).
- `masking.masked_distribution`: −inf trước softmax; entropy chỉ trên action hợp lệ; không còn action hợp lệ thì raise.
  Training dùng sample (RNG riêng), eval dùng argmax.
- Chạy trên FakeEnvironment: shape đúng, không bao giờ sample action sai mask, backward chạy được.
