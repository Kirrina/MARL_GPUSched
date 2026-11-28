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

**File:** `tests/contracts/golden/f1_*.json` … `f6_*.json`, `tests/contracts/test_golden_observations.py`.
**Cẩm nang:** mục 5.1, Phụ lục B.

| Fixture | Trạng thái | Phải ghi giá trị tính tay |
|---|---|---|
| F1 | Cluster trống, job 2/4/16 | `cluster_stats` (h4 = 1), `eligible_nodes`, C\* |
| F2 | Một cluster có GPU free `[4,2,2,0]` | h0..h4 = (1,0,2,0,1)/4, u, F_norm, B4 = 0.5 |
| F3 | Một cluster không có node hợp lệ | C\* = 0 (`C_STAR_SENTINEL`), `v_eligible` = 0, `n_eligible_frac` = 0 |
| F4 | Đang ở Forward lần 2 | `visited_flags`, `q_j` = 1, `forward_mask` toàn False (K=3) |
| F5 | Queue rỗng | p̃ = p |
| F6 | p̃ = (0.2, 0.3, 0.5) | ΔF: 1 GPU vào node trống = +1.5; 2 GPU vào node còn 2 = −1.0; 4 GPU vào node trống = 0 |

**Việc phải làm**
- Mỗi JSON có `_doc` mô tả trạng thái, `hand_calc` (các bước tính) và `expected` (theo mẫu `s01_*.json`).
- Test đọc JSON, dựng DecisionPoint bằng `contracts.formulas` cùng các helper trong test (**chưa** dùng `sim/`),
  rồi so với `expected` và chạy `check_decision_point`.
- Người **không** viết fixture phải tự tính lại bằng tay rồi ký vào `_doc` ("checked_by").

**Xong khi:** bỏ skip `test_golden_f1_to_f6_hand_calculated`, test xanh, có `checked_by`.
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
