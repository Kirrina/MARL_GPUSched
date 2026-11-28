# Phân công cho 2 thành viên

> Thay **Thành viên 1** / **Thành viên 2** bằng tên thật (tìm và thay trong file này và `docs/PROGRESS.md`).

**Nguyên tắc chia:** Thành viên 1 chủ yếu làm **phía Environment** (simulator, baseline, calibration). Thành viên 2
chủ yếu làm **phía Learning** (dữ liệu, reward, mạng, rollout, trainer, evaluator). Hai phía chỉ gặp nhau qua
`contracts/`, nên mỗi người làm độc lập trong phần của mình. Trong mỗi cụm, hai người làm **song song**.
Xong task của mình thì **review task của người kia**. Cụm sau chỉ bắt đầu khi cả hai đã xong cụm trước.

Hai người được đổi task cho nhau nếu thống nhất trước, và phải ghi lại trong `docs/PROGRESS.md`.

## Tổng quan

| Cụm | Thành viên 1 (Environment) | Thành viên 2 (Learning) | Làm chung |
|---|---|---|---|
| 0 | T0.2 Golden F1–F6 · T0.4 FakeEventLog (2 ngày) | T0.3 FakeEnvironment (1.5 ngày) | T0.1 Ký hợp đồng (1 buổi) |
| 1 | T1.1 Mô hình tài nguyên · T1.2 Event heap (5 ngày) | T1.3 Workload synthetic · T1.4 Reward (4 ngày) | — |
| 2 | T2.1 Cost · T2.2 DecisionPoint · T2.3 Gate/queue (8 ngày) | T2.4 Mạng neural + masking (6 ngày) | — |
| 3 | T3.1 Attempt · T3.2 Vòng simulator · T3.3 Clone (6.5 ngày) | T3.4 Rollout + n-step (3 ngày) | — |
| 4 | T4.1 4 baseline · T4.2 Chạy baseline (2.5 ngày) | T4.3 Evaluator (4.5 ngày) | T4.4 IC1 (1 ngày) |
| 5 | T5.1 Calibration · T5.2 Shadow · T5.4 Checkpoint (4 ngày) | T5.3 Trainer (5 ngày) | — |
| 6 | T6.2 Chạy MARL · T6.3 Baseline nhiều seed + biểu đồ (4 ngày) | T6.1 Philly (3 ngày) | T6.4 IC3 + viết kết quả (2 ngày) |
| **Tổng** | **≈ 32 ngày công** | **≈ 27 ngày công** | **≈ 4 ngày công** |

Ở Cụm 3, Thành viên 2 có ít việc hơn. Nếu xong T3.4 sớm thì bắt đầu luôn T4.3 (evaluator chạy trên FakeEventLog, không
phụ thuộc Cụm 3), hoặc T6.1 Philly. Hai task này không phụ thuộc simulator.

---

## Thành viên 1 — làm theo thứ tự này

| Thứ tự | Task | Mở file | Test phải chạy thật | Phiếu chi tiết |
|---|---|---|---|---|
| 1 | T0.1 Ký hợp đồng (cùng TV2) | `docs/NEEDS-SIGNOFF.md` | `pytest tests/contracts` | `clusters/CUM_0.md` |
| 2 | T0.2 Golden F1–F6 | `tests/contracts/golden/` | `tests/contracts/test_golden_observations.py` | `CUM_0.md` |
| 3 | T0.4 FakeEventLog | `src/gpusched/eval/fake_event_log.py` | `tests/eval/test_fake_event_log.py` | `CUM_0.md` |
| 4 | T1.1 Mô hình tài nguyên | `src/gpusched/sim/models.py` | `tests/sim/test_models.py` | `CUM_1.md` |
| 5 | T1.2 Event heap | `src/gpusched/sim/events.py` | `tests/sim/test_events.py` | `CUM_1.md` |
| 6 | T2.1 Cost | `src/gpusched/sim/cost.py` | `tests/sim/test_cost.py` | `CUM_2.md` |
| 7 | T2.2 DecisionPoint | `src/gpusched/sim/observations.py` | `tests/sim/test_observations.py` | `CUM_2.md` |
| 8 | T2.3 Gate + queue | `src/gpusched/sim/queue.py` | `tests/sim/test_queue.py` | `CUM_2.md` |
| 9 | T3.1 Attempt | `src/gpusched/sim/attempt.py` | `tests/sim/test_attempt.py` | `CUM_3.md` |
| 10 | T3.2 Vòng simulator | `src/gpusched/sim/simulator.py` | `tests/sim/test_simulator.py` (TST03, TST12, EPISODE) | `CUM_3.md` |
| 11 | T3.3 Clone | `src/gpusched/sim/simulator.py` | `tests/sim/test_simulator.py` (TST21, TST22) | `CUM_3.md` |
| 12 | T4.1 4 baseline | `src/gpusched/baselines/policies.py` | `tests/baselines/test_policies.py` | `CUM_4.md` |
| 13 | T4.2 Chạy baseline | `src/gpusched/experiments/run_baselines.py` | chạy tay, lưu log vào `results/` | `CUM_4.md` |
| 14 | T4.4 IC1 (cùng TV2) | `tests/integration/test_ic1.py` | chính nó | `CUM_4.md` |
| 15 | T5.1 Calibration | `src/gpusched/calibration/random_valid.py` | `tests/calibration/test_random_valid.py` | `CUM_5.md` |
| 16 | T5.2 Shadow | `src/gpusched/learning/shadow.py` | `tests/learning/test_shadow.py` | `CUM_5.md` |
| 17 | T5.4 Checkpoint | `src/gpusched/learning/checkpoint.py` | `tests/learning/test_checkpoint.py` | `CUM_5.md` |
| 18 | T6.2 Chạy MARL nhiều seed | `src/gpusched/experiments/run_marl.py` | chạy tay | `CUM_6.md` |
| 19 | T6.3 Baseline nhiều seed + biểu đồ | `results/` | chạy tay | `CUM_6.md` |
| 20 | T6.4 IC3 + viết kết quả (cùng TV2) | báo cáo | — | `CUM_6.md` |

**Review cho Thành viên 2:** T0.3, T1.3, T1.4, T2.4, T3.4, T4.3, T5.3, T6.1.

T5.2 và T5.4 tuy nằm trong `learning/` nhưng giao cho Thành viên 1, vì shadow cần hiểu rõ `clone()` mà TV1 đã viết
ở T3.3; còn checkpoint thì nhỏ và giúp cân việc. Thành viên 2 sẽ review hai task này.

## Thành viên 2 — làm theo thứ tự này

| Thứ tự | Task | Mở file | Test phải chạy thật | Phiếu chi tiết |
|---|---|---|---|---|
| 1 | T0.1 Ký hợp đồng (cùng TV1) | `docs/NEEDS-SIGNOFF.md` | `pytest tests/contracts` | `clusters/CUM_0.md` |
| 2 | T0.3 FakeEnvironment | `src/gpusched/learning/fake_environment.py` | `tests/learning/test_fake_environment.py` | `CUM_0.md` |
| 3 | T1.3 Workload synthetic | `src/gpusched/workload/synthetic.py`, `cpu_ram.py`, `build.py` | `tests/workload/test_synthetic.py` | `CUM_1.md` |
| 4 | T1.4 Reward | `src/gpusched/learning/rewards.py` | `tests/learning/test_rewards.py` | `CUM_1.md` |
| 5 | T2.4 Mạng neural | `src/gpusched/learning/networks.py`, `masking.py` | `tests/learning/test_networks.py` | `CUM_2.md` |
| 6 | T3.4 Rollout + n-step | `src/gpusched/learning/rollout.py` | `tests/learning/test_rollout.py` | `CUM_3.md` |
| 7 | T4.3 Evaluator | `src/gpusched/eval/metrics.py`, `evaluator.py` | `tests/eval/test_metrics.py` | `CUM_4.md` |
| 8 | T4.4 IC1 (cùng TV1) | `tests/integration/test_ic1.py` | chính nó | `CUM_4.md` |
| 9 | T5.3 Trainer | `src/gpusched/learning/trainer.py`, `eval/diagnostics.py` | `tests/integration/test_ic2.py` | `CUM_5.md` |
| 10 | T6.1 Philly | `src/gpusched/workload/philly.py` | `tests/workload/test_philly.py` | `CUM_6.md` |
| 11 | T6.4 IC3 + viết kết quả (cùng TV1) | báo cáo | — | `CUM_6.md` |

**Review cho Thành viên 1:** T0.2, T0.4, T1.1, T1.2, T2.1–T2.3, T3.1–T3.3, T4.1, T5.1, T5.2, T5.4.

---

## Ngày đầu tiên (cả hai)

```bash
git clone <repo> && cd marl-gpu-scheduling
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # Thành viên 2 thêm: pip install -e ".[dev,learning]"
pytest -q                          # phải xanh: 33 passed, còn lại skip
python -m gpusched status          # xem cụm nào đang mở
```

1. Đọc `README.md`, sau đó `src/gpusched/contracts/shared.py`, rồi phiếu Cụm 0 (`docs/clusters/CUM_0.md`).
2. Ngồi cùng nhau làm T0.1: đi qua `docs/NEEDS-SIGNOFF.md`, ký mục 1–8.
3. Mỗi người mở task đầu tiên trong bảng của mình, tạo nhánh `git switch -c t0.2-golden` (đổi theo mã task) và bắt đầu.

## Quy trình cho mỗi task

1. Ghi "Đang làm" vào `docs/PROGRESS.md`.
2. Đọc phiếu trong `docs/clusters/CUM_x.md` và docstring `TODO(Cx)` ở đầu file.
3. Viết code, bỏ `@pytest.mark.skip` của test thuộc task, viết test thật.
4. Chạy `pytest -q` và `ruff check src tests`.
5. Mở PR theo mẫu, nhờ người kia review, rồi merge. Ghi "Xong" vào `PROGRESS.md`.
