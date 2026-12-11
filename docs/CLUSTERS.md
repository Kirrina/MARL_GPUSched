# Lộ trình 7 cụm tuần tự

Mỗi cụm gồm các task **độc lập với nhau** nên làm song song được. Cụm sau chỉ dùng kết quả của cụm trước.
Ước lượng ngày công là số thô để cân việc, không phải deadline.

```
Cụm 0  Hợp đồng & mock ──► Cụm 1  Tài nguyên & dữ liệu ──► Cụm 2  Cost/quan sát/Gate + mạng
                                                                     │
Cụm 6  Philly & thực nghiệm ◄── Cụm 5  Huấn luyện (IC2) ◄── Cụm 4  Baseline & đánh giá (IC1) ◄── Cụm 3  Simulator & rollout
```

Thành viên 2 (phía Learning) luôn có việc ngay từ đầu: networks (Cụm 2) và rollout (Cụm 3) chạy trên **FakeEnvironment** của Cụm 0,
chưa cần simulator thật. Vì vậy hai người không phải chờ nhau.

## Bảng tổng

| Cụm | Task | Nội dung | Ngày công | Người làm* |
|---|---|---|---|---|
| **0** | T0.1 | Ký hợp đồng C0–C3, các điểm trong NEEDS-SIGNOFF | 1 (cả nhóm) | Cả hai |
| | T0.2 | 6 golden fixtures F1–F6 tính tay | 1.5 | Thành viên 1 |
| | T0.3 | FakeEnvironment | 1.5 | Thành viên 2 |
| | T0.4 | FakeEventLog + kết quả tính tay | 0.5 | Thành viên 1 |
| **1** | T1.1 | `sim/models.py`: allocate/release nguyên tử, invariants | 3 | Thành viên 1 |
| | T1.2 | `sim/events.py`: event heap, ExecutionManager | 2 | Thành viên 1 |
| | T1.3 | `workload/`: synthetic, CPU/RAM, CLI | 3 | Thành viên 2 |
| | T1.4 | `learning/rewards.py`: reward từ facts | 1 | Thành viên 2 |
| **2** | T2.1 | `sim/cost.py`: EMA, p̃, ΔF/ΔL/C, C\*, cluster_stats | 3 | Thành viên 1 |
| | T2.2 | `sim/observations.py`: DecisionPoint C2 | 2 | Thành viên 1 |
| | T2.3 | `sim/queue.py`: Gate, sweep, defer, PRIORITY_LOCK | 3 | Thành viên 1 |
| | T2.4 | `learning/networks.py` + `masking.py` trên fake | 6 | Thành viên 2 |
| **3** | T3.1 | `sim/attempt.py`: state machine Management→Cluster\*→Allocate | 2 | Thành viên 1 |
| | T3.2 | `sim/simulator.py`: vòng điều khiển + Event Log | 3 | Thành viên 1 |
| | T3.3 | `clone()` + `state_fingerprint()` | 1.5 | Thành viên 1 |
| | T3.4 | `learning/rollout.py`: 2 buffer, JobTrajectory, n-step | 3 | Thành viên 2 |
| **4** | T4.1 | `baselines/policies.py`: 4 baseline | 2 | Thành viên 1 |
| | T4.2 | `experiments/run_baselines.py` | 0.5 | Thành viên 1 |
| | T4.3 | `eval/metrics.py` + `evaluator.py` | 4.5 | Thành viên 2 |
| | T4.4 | IC1: mạng forward trên DecisionPoint thật | 1 | Cả hai |
| **5** | T5.1 | `calibration/random_valid.py`: L_scale | 1 | Thành viên 1 |
| | T5.2 | `learning/shadow.py`: shadow bootstrap | 2 | Thành viên 1 |
| | T5.3 | `learning/trainer.py` + `eval/diagnostics.py` | 5 | Thành viên 2 |
| | T5.4 | `learning/checkpoint.py` | 1 | Thành viên 1 |
| **6** | T6.1 | `workload/philly.py` (D4) | 3 | Thành viên 2 |
| | T6.2 | `experiments/run_marl.py`: train/val/test nhiều seed | 2 | Thành viên 1 |
| | T6.3 | Baseline nhiều seed + biểu đồ | 2 | Thành viên 1 |
| | T6.4 | Sanity IC3 + viết kết quả | 2 | Cả hai |

\* *Thành viên 1 = phía Environment, Thành viên 2 = phía Learning. Danh sách task theo thứ tự cho từng người, kèm file cần mở và test cần chạy: `docs/PHAN_CONG.md`. Ở Cụm 3, Thành viên 2 ít việc hơn nên làm trước T4.3 hoặc T6.1 (không phụ thuộc simulator).*

## Cổng nghiệm thu từng cụm

| Cụm | Điều kiện qua cổng |
|---|---|
| 0 | `tests/contracts` xanh; 6 golden F1–F6 được **cả hai** kiểm tay; FakeEnvironment qua `check_decision_point` và `check_clone_contract`; NEEDS-SIGNOFF mục 1–8 đã ký |
| 1 | TST01, TST02, TST11-đv, TST12-đv, W06, D3, TST18-syn, QD1 chạy thật và xanh; tạo được `workloads/syn_065_s0.json` |
| 2 | TST03-đv, TST04, TST07–TST11, TST15, QD3, golden khớp `contracts/examples.py` |
| 3 | TST03, 05, 06, 12, 13, 14, 19, 21, 22 + FirstFit chạy hết một episode synthetic tới Terminal, invariants giữ |
| 4 (IC1) | D2, TST16, TST17, QD3 pooled, IC1: 4 baseline có Event Log, evaluator ra bảng metric, mạng forward trên C2 thật |
| 5 (IC2) | D1, QD2, TST14 (shadow), TST20, IC2: một episode train end-to-end, đã gọi `require_ready_for_training()` |
| 6 (IC3) | TST18 (Philly) có evidence schema thật; MARL vs Random Valid trên workload dễ, cùng C1 hash, ≥ 5 seed; thắng hay thua đều báo đúng |

## Đối chiếu với Cẩm nang đồng đội V1

Cẩm nang dùng cùng tên package (`gpusched`) và phần lớn tên file giống repo này. Cẩm nang chia việc theo A/B,
repo chia theo task. Phần thuật toán trong mỗi phiếu của cẩm nang vẫn là hướng dẫn chi tiết cho task tương ứng.

| Phiếu cẩm nang | Task | Khác biệt cần biết |
|---|---|---|
| IC0, A.0 | T0.1, T0.2 | `shared.py` chỉ re-export; hợp đồng tách thành `config.py`, `decision.py`, `workload_file.py` (thay `io.py`), `event_log.py`, `protocols.py`, `validators.py` (thay `validation.py`) |
| A1 | T1.1 | Logic nằm trong class `ResourceModel` (`sim/models.py`); schema `Node/Cluster/Job` ở `contracts/env_schema.py` |
| A2 | T1.2, T3.2, T3.3 | Heap + ExecutionManager ở `sim/events.py`; `EventSimulator` ở `sim/simulator.py` |
| A3 | T2.3, T3.1 | Gate + queue ở `sim/queue.py`; attempt ở `sim/attempt.py` |
| A4 | T2.1, T2.2 | Pure helpers **đã có** ở `contracts/formulas.py` (dùng chung với eval) |
| A5 | T4.1 | Adapter 2 bước đã viết ở `baselines/base.py`; `RRClusterBestFit` tên là `RoundRobinBestFit` |
| A6 | T5.1 | Percentile dùng `formulas.percentile_nearest_rank` |
| B1 | T1.3, T6.1 | Seed: `contracts/seeds.py`; arrival rate: `WorkloadConfig.arrival_rate` |
| B2 | T2.4 | `networks.py` + `masking.py` |
| B3a | T1.4 | Cẩm nang ghi "đã hoạt động", thực tế **chưa viết**: đây là T1.4 |
| B3b | T3.4 | `Transition`, `JobTrajectory` ở `learning/rollout.py` (không nằm trong contracts) |
| B3c, B3d | T5.2, T5.3, T5.4 | Trainer phải gọi `require_ready_for_training()` |
| B4 | T4.3 | `b4`, `cpu_ram_blocked` có sẵn ở `formulas`; QD3 dùng pooled |
| Mock | T0.3, T0.4 | `learning/fake_environment.py`, `eval/fake_event_log.py` |

Lệnh trong cẩm nang không có ở repo này: `scripts/check_import_boundaries.py` (đã thay bằng test trong `pytest`),
`make ...`, `configs/v1.yaml` (repo dùng `configs/v1_default.json` **có loader**).
