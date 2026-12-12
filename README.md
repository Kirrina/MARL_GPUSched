# MARL GPU Scheduling V1

Hierarchical MARL (Management A2C + Shared Cluster A2C) nhằm giảm phân mảnh GPU trên hệ thống nhiều cluster.

- Đặc tả kỹ thuật: [`docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md`](docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md)
- **Demo trực tuyến:** [Mở ứng dụng GPU Scheduling Demo](https://marlgpusched-aqrbdztuxrscklqgeedht9.streamlit.app/)

Demo chạy trên các policy MARL đã huấn luyện (seed 0, 1, 2), cho phép mô phỏng và so sánh trực tiếp với các baseline.

> **Phạm vi hiện tại:** repo gồm huấn luyện offline và đánh giá trong simulator. Chưa có server/scheduler chạy thật và chưa có học liên tục. Xem [Hướng phát triển](#hướng-phát-triển).

## Mục lục

1. [Tổng quan kiến trúc](#tổng-quan-kiến-trúc)
2. [Kết quả chính](#kết-quả-chính)
3. [Cấu trúc repo](#cấu-trúc-repo)
4. [Manual (docs/MANUAL.md)](#manual)
5. [Hướng phát triển](#hướng-phát-triển)

## Tổng quan kiến trúc

Hệ thống gồm hai tầng agent học tăng cường (A2C):

- **Management A2C**: điều phối job giữa các cluster.
- **Shared Cluster A2C**: một mạng dùng chung cho các cluster, quyết định đặt job vào node/GPU bên trong cluster.

Bốn baseline dùng để so sánh:

| Baseline | Mô tả ngắn |
|---|---|
| `best_fit` | Chọn vị trí vừa khít nhất |
| `first_fit` | Chọn vị trí hợp lệ đầu tiên |
| `rr_best_fit` | Round-robin giữa các cluster, Best Fit trong cluster |
| `random_valid` | Chọn ngẫu nhiên trong các vị trí hợp lệ |

Các metric chính: phân mảnh (`f_eval`), `b4`, mất cân bằng tải (`load_imbalance`), thời gian chờ (`waiting_mean`, `waiting_p95`). Định nghĩa chi tiết xem trong đặc tả.

## Kết quả chính

Đánh giá trên 4 workload test (3 mức tải Philly và 1 stress workload GPU-heavy), cấu hình `configs/v1_calibrated_philly_pooled.json`.

- **MARL**: policy `marl_argmax`, mean ± std trên 3 seed (0, 1, 2).
- **random_valid**: mean ± std trên 5 seed.
- **best_fit, first_fit, rr_best_fit**: xác định (deterministic) nên không có độ lệch giữa seed.
- Số liệu lấy từ `results/t6_2_profile_mix_selected_3seed/combined_metrics.csv`.

### Phân mảnh `f_eval` (thấp hơn là tốt hơn)

| Workload | MARL | best_fit | first_fit | rr_best_fit | random_valid |
|---|---|---|---|---|---|
| Philly tải 40% | 0.269 ± 0.032 | **0.246** | 0.258 | 0.304 | 0.388 ± 0.011 |
| Philly tải 65% | 0.785 ± 0.045 | 0.902 | **0.723** | 0.806 | 0.875 ± 0.044 |
| Philly tải 85% | 0.652 ± 0.057 | **0.635** | 0.668 | 0.642 | 0.659 ± 0.031 |
| Stress GPU-heavy 85% | 1.762 ± 0.059 | **1.702** | 1.811 | 2.204 | 2.323 ± 0.038 |

### Mất cân bằng tải `load_imbalance` (thấp hơn là tốt hơn)

| Workload | MARL | best_fit | first_fit | rr_best_fit | random_valid |
|---|---|---|---|---|---|
| Philly tải 40% | **0.0061 ± 0.0005** | 0.0184 | 0.0231 | 0.0103 | 0.0090 ± 0.0014 |
| Philly tải 65% | **0.0070 ± 0.0002** | 0.0111 | 0.0175 | 0.0156 | 0.0102 ± 0.0019 |
| Philly tải 85% | 0.0089 ± 0.0008 | 0.0092 | 0.0109 | 0.0104 | **0.0075 ± 0.0008** |
| Stress GPU-heavy 85% | 0.0105 ± 0.0004 | 0.0253 | 0.0258 | **0.0096** | 0.0146 ± 0.0006 |

### Thời gian chờ trung bình `waiting_mean` (thấp hơn là tốt hơn, đơn vị thời gian mô phỏng)

| Workload | MARL | best_fit | first_fit | rr_best_fit | random_valid |
|---|---|---|---|---|---|
| Philly tải 40% | 163,789 ± 27,193 | **148,121** | 154,500 | 160,308 | 174,084 ± 5,214 |
| Philly tải 65% | 239,643 ± 9,912 | 277,244 | **227,489** | 239,957 | 249,062 ± 13,854 |
| Philly tải 85% | 294,052 ± 16,643 | 318,790 | **290,487** | 314,928 | 305,969 ± 20,236 |
| Stress GPU-heavy 85% | 0.356 ± 0.005 | **0.348** | 0.358 | 0.388 | 0.395 ± 0.011 |

(Stress workload có thang thời gian khác Philly nên giá trị chờ nhỏ hơn nhiều; không so sánh trực tiếp giữa hai nhóm.)

### Nhận xét

- MARL **giảm mất cân bằng tải** so với Best Fit ở cả 4 workload (rõ nhất ở tải 40%, 65% và stress), nhưng ở tải 85% chỉ ngang Best Fit.
- Về phân mảnh, MARL **tốt hơn Best Fit rõ rệt ở tải 65%** (0.785 so với 0.902) nhưng **kém hơn một chút** ở tải 40%, 85% và stress. Ở tải 65% First Fit còn thấp hơn MARL (0.723).
- MARL tốt hơn hẳn `random_valid` và `rr_best_fit` ở workload stress.
- Chỉ có 3 seed nên độ lệch chuẩn mang tính tham khảo; chưa có kiểm định thống kê.
- Toàn bộ kết quả là từ mô phỏng, chưa kiểm chứng trên cluster thực.

Đồ thị theo từng workload được sinh bằng `scripts/plot_metrics.py` (xem mục 6 của `docs/MANUAL.md`).

## Cấu trúc repo

```
src/gpusched/
  contracts/   C0–C3: config, decision, workload_file, event_log, protocols, formulas, validators...
               shared.py = điểm vào nhanh, re-export toàn bộ hợp đồng
  sim/         models, events, cost, observations, queue, attempt, simulator        ┐ phía Environment
  baselines/   base (adapter), policies (4 baseline)                                │ không import
  calibration/ random_valid (L_scale)                                               ┘ phía Learning
  learning/    fake_environment, rewards, networks, masking, rollout, shadow, trainer, checkpoint ┐ phía Learning
  workload/    synthetic, cpu_ram, build (CLI), philly                                            │ không import
  eval/        fake_event_log, metrics, evaluator, diagnostics                                    ┘ phía Environment
  experiments/ run_baselines, run_marl (ghép hai phía)
tests/         cùng cấu trúc; tests/contracts đã xanh
configs/v1_default.json   sinh từ contracts/config.py (python scripts/generate_default_config.py)
docs/          CLUSTERS, clusters/CUM_0..6, PROGRESS, DECISIONS, NEEDS-SIGNOFF, TEST_MATRIX, CONTRACT_CHANGELOG, spec/
```

## Manual

Hướng dẫn đầy đủ để tái tạo workload, train MARL (3 seed), chạy baseline, gộp kết quả và vẽ đồ thị nằm ở **[`docs/MANUAL.md`](docs/MANUAL.md)**. Hiện chưa có quickstart rút gọn; đây là cách chạy lại toàn bộ pipeline. Trước khi chạy lại, xem mục 0 của manual về việc dọn `results/`.

## Hướng phát triển

Hiện tại repo chỉ gồm huấn luyện offline và đánh giá trong simulator. Các hướng tiếp theo:

- Xây dựng server/scheduler chạy thật, đưa policy vào vận hành ngoài simulator.
- Hỗ trợ học liên tục (online learning): policy tự cập nhật từ dữ liệu mới thay vì train offline lại từ đầu.
- Kiểm chứng trên cluster thực, không chỉ trên mô phỏng.
