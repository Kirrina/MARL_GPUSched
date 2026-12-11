# Bảng nhận việc và tiến độ

Trạng thái: `Chờ` → `Đang làm` → `Review` → `Xong`. Người làm đã được gán sẵn theo `docs/PHAN_CONG.md`
(đổi thì hai người thống nhất trước và sửa ở đây). Chỉ làm task của **cụm đang mở**.
Kiểm tra nhanh: `python -m gpusched status`.

| Cụm | Ngày mở | Ngày qua cổng | Ghi chú |
|---|---|---|---|
| 0 | 25/11/2026 | | |
| 1 | | | |
| 2 | | | |
| 3 | | 06/12/2026 | 0 TODO, 0 test skip. |
| 4 | | | |
| 5 | | | |
| 6 | | | |

| Task | Nội dung | Ước lượng | Người làm | Người review | Trạng thái | PR / ghi chú |
|---|---|---|---|---|---|---|
| T0.1 | Ký hợp đồng C0–C3 | 1 | Cả nhóm | — | xong | |
| T0.2 | Golden F1–F6 | 1.5 | Thành viên 1 | Thành viên 2 | Review | Đã lưu đủ 6 fixture và chạy test hợp đồng. Bản tính tay F2–F6 đã được đối chiếu. |
| T0.3 | FakeEnvironment | 1.5 | Thành viên 2 | Thành viên 1 | xong | |
| T0.4 | FakeEventLog | 0.5 | Thành viên 1 | Thành viên 2 | xong | |
| T1.1 | sim/models.py | 3 | Thành viên 1 | Thành viên 2 | xong | |
| T1.2 | sim/events.py | 2 | Thành viên 1 | Thành viên 2 | xong | |
| T1.3 | workload synthetic + CLI | 3 | Thành viên 2 | Thành viên 1 | xong | |
| T1.4 | learning/rewards.py | 1 | Thành viên 2 | Thành viên 1 | xong | |
| T2.1 | sim/cost.py | 3 | Thành viên 1 | Thành viên 2 | Review | TST07, TST08 và QD3 đã qua. |
| T2.2 | sim/observations.py | 2 | Thành viên 1 | Thành viên 2 | Review | TST04 và đối chiếu golden F1–F6 trên simulator đã qua. |
| T2.3 | sim/queue.py | 3 | Thành viên 1 | Thành viên 2 | Review | TST03 đơn vị, TST09, TST10 và TST11 đã qua. |
| T2.4 | learning/networks.py + masking.py | 6 | Thành viên 2 | Thành viên 1 | Review | Hai ca TST15 đã qua trên CPU và CUDA. |
| T3.1 | sim/attempt.py | 2 | Thành viên 1 | Thành viên 2 | Xong | TST05, TST06, TST19, INVALID và kiểm thử retry đã qua. |
| T3.2 | sim/simulator.py (vòng điều khiển) | 3 | Thành viên 1 | Thành viên 2 | Xong | TST03, TST12 và episode 500 job đã qua. |
| T3.3 | clone + fingerprint | 1.5 | Thành viên 1 | Thành viên 2 | Xong | TST21 và TST22 đã qua. |
| T3.4 | learning/rollout.py | 3 | Thành viên 2 | Thành viên 1 | Xong | TST13 và TST14 đã qua. |
| T4.1 | baselines/policies.py | 2 | Thành viên 1 | Thành viên 2 | Chờ | |
| T4.2 | experiments/run_baselines.py | 0.5 | Thành viên 1 | Thành viên 2 | Chờ | |
| T4.3 | eval/metrics.py + evaluator.py | 4.5 | Thành viên 2 | Thành viên 1 | Chờ | |
| T4.4 | Kiểm tra agent trên EventSimulator | 1 | Cả hai | — | Review | IC1 đã qua trên CPU. Agent chọn SELECT_CLUSTER theo mask Management, rồi chọn ALLOCATE hoặc FORWARD theo mask Cluster. Cả 5 job đều hoàn tất. |
| T5.1 | calibration L_scale | 1 | Thành viên 1 | Thành viên 2 | Chờ | |
| T5.2 | learning/shadow.py | 2 | Thành viên 1 | Thành viên 2 | Chờ | |
| T5.3 | learning/trainer.py + diagnostics | 5 | Thành viên 2 | Thành viên 1 | Chờ | |
| T5.4 | learning/checkpoint.py | 1 | Thành viên 1 | Thành viên 2 | Chờ | |
| T6.1 | workload/philly.py | 3 | Thành viên 2 | Thành viên 1 | Chờ | |
| T6.2 | experiments/run_marl.py | 2 | Thành viên 1 | Thành viên 2 | Chờ | |
| T6.3 | Baseline nhiều seed + biểu đồ | 2 | Thành viên 1 | Thành viên 2 | Chờ | |
| T6.4 | Sanity IC3 + kết quả | 2 | Cả nhóm | — | Chờ | |
