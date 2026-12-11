# Cụm 0 — Ký hợp đồng, golden fixtures, mock (IC0)

**Mục tiêu:** cả nhóm hiểu và ký cùng một hợp đồng C0–C3, có bộ số tính tay làm "trọng tài", và có mock để phía
Learning làm việc ngay mà không phải chờ simulator.
**Đã có sẵn:** toàn bộ `contracts/` cùng test xanh (`tests/contracts`), `contracts/examples.py` (golden s01),
`tests/contracts/fake_sim.py` (mock tối thiểu, làm mẫu).
**Cổng:** xem `docs/CLUSTERS.md`.

---

## T0.1 — Ký hợp đồng (cả nhóm, ~1 buổi)

**Đọc:** `README.md` → `contracts/shared.py` → `config.py`, `decision.py`, `workload_file.py`, `event_log.py`,
`protocols.py` → `docs/NEEDS-SIGNOFF.md` → spec mục 2–4.

**Việc phải làm**
- Cùng đi qua từng mục trong `docs/NEEDS-SIGNOFF.md`. Với mỗi mục: đồng ý giá trị hiện tại hoặc đổi (đổi thì làm theo `CONTRIBUTING.md` mục 3).
- Chốt thứ tự logits của Cluster Actor: `[M allocate || K forward]` (đề xuất).
- Chốt cách xử lý action sai mask: `PlacementResult(INVALID)`, không đổi state; `runner.run_episode` raise `InvalidActionError`.
- Ghi tên người ký và ngày vào `docs/NEEDS-SIGNOFF.md` và `docs/DECISIONS.md`.

**Xong khi:** mục 1–8 của NEEDS-SIGNOFF có trạng thái `ĐÃ KÝ`. Các mục TUNE (hệ số reward…) được phép để
"chưa ký" nhưng phải ghi rõ khi nào sẽ ký (trước Cụm 5).

---

## T0.2 — 6 golden fixtures F1–F6 (~1.5 ngày)

Fixture F1 nằm trong `tests/contracts/golden/s01_*.json`. F2–F6 dùng các file `f2_*.json` đến `f6_*.json` trong cùng thư mục. Test nằm ở `tests/contracts/test_golden_observations.py`.
**Cẩm nang:** mục 5.1, Phụ lục B.

| Fixture | Trạng thái | Giá trị tính tay |
|---|---|---|
| F1 | Hệ thống trống, job 2 GPU / 4 CPU / 16 GiB | `h4 = 1`, mọi node hợp lệ, `C* = 769/1440 ≈ 0.5340277778` |
| F2 | Cluster 0 còn `[4, 2, 2, 0]` GPU, p̃ đều | Histogram `[0.25, 0, 0.5, 0, 0.25]`, `u = 1/2`, `F_norm = 1/3`, `B4 ≈ 1/2` |
| F3 | Cluster 0 kín GPU, các cluster khác trống | `eligible_nodes[0] = [False, False, False, False]`, `n_eligible_frac = 0`, `C* = 0.0`, `v_eligible = 0` |
| F4 | Sau hai lần Forward theo đường `0 → 1 → 2`, hệ thống còn trống | `visited_flags = [1, 1, 1]`, `q_j = 1`, `forward_mask = [False, False, False]`, `alloc_mask = [True, True, True, True]` |
| F5 | Queue rỗng với `p = (0.2, 0.3, 0.5)` | `p̃ = (0.2, 0.3, 0.5)` |
| F6 | `p̃ = (0.2, 0.3, 0.5)`, ba ca còn GPU `4 → 3`, `2 → 0`, `4 → 0` | `F_max = 1.5`. Các giá trị `ΔF` lần lượt là `+1.5`, `−1.0`, `0`. Sau chuẩn hóa được `+1`, `−2/3`, `0`. |

**Việc phải làm**
- Mỗi JSON có `_doc` mô tả trạng thái, `hand_calc` (các bước tính) và `expected` (theo mẫu `s01_*.json`).
- Test đọc JSON, dựng DecisionPoint bằng `contracts.formulas` cùng các helper trong test (**chưa** dùng `sim/`),
  rồi so với `expected` và chạy `check_decision_point`.
- Người **không** viết fixture phải tự tính lại bằng tay rồi ký vào `_doc` ("checked_by").

Hoàn tất khi cả sáu test golden chạy xanh và các fixture có xác nhận `checked_by`.
Từ Cụm 2, `sim/observations.py` phải khớp các fixture này.

---

## T0.3 — FakeEnvironment (~1.5 ngày)

**File:** `src/gpusched/learning/fake_environment.py`, `tests/learning/test_fake_environment.py`.

**Input → Output:** `reset(jobs)` → chuỗi `DecisionPoint` / `PlacementResult` → `Terminal`.

**Việc phải làm**
- Mỗi job: MANAGEMENT → 0..K−1 lần FORWARD (có cả forced lẫn proactive) → ALLOCATE. RNG riêng theo `seed`.
- DecisionPoint dựng từ `contracts.examples`, nhưng ngẫu nhiên hoá eligibility. Có trường hợp cluster không eligible
  (C\* = sentinel 0, `v_eligible` = 0). Mọi DecisionPoint phải qua `check_decision_point`.
- `PlacementResult` nhất quán: `forward_index` tăng từ 1, `is_forced` đúng, `placement_cost` hữu hạn, `job_id`, `attempt_id`.
- Action sai mask → `INVALID`, không đổi state.
- `clone()` deepcopy cả RNG; `state_fingerprint()`. `check_clone_contract(FakeEnvironment, scheduler, jobs) == []`.

**Xong khi:** test xanh; T2.4 và T3.4 dùng được mock này.

---

## T0.4 — FakeEventLog (~0.5 ngày)

**File:** `src/gpusched/eval/fake_event_log.py`, `tests/eval/test_fake_event_log.py`.

**Việc phải làm**
- Kịch bản nhỏ tính tay được: ví dụ K=1, M=2, 3 job, có ít nhất một DEFER và các SELECT_CLUSTER mang `n_g`/`n_blocked`;
  một bản ghi có `n_g` = 0 thì ratio = None.
- Trả về `(jobs C1, records C3, expected_metrics)`. `expected_metrics` gồm utilization time-average,
  B4 time-average, waiting mean, pooled blocked ratio, tính **bằng tay** (ghi các bước tính trong docstring).
- Records sắp theo thời gian; roundtrip `EventLogWriter` → `read_event_log` giữ nguyên.

**Xong khi:** test xanh; T4.3 dùng `expected_metrics` làm test.
