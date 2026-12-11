# MARL GPU Scheduling V1 — repo initial

Hierarchical MARL (Management A2C + Shared Cluster A2C) giảm phân mảnh GPU trên hệ thống nhiều cluster.
Đặc tả: [`docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md`](docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md).

> **Đây là skeleton, chưa phải hệ thống chạy được.** Phần đã viết xong và có test là hợp đồng chung (`contracts/`).
> Mọi module còn lại là khung có chữ ký hàm + `TODO(Cx)`. Test đang `skip` nghĩa là **chưa làm**, không phải đã đạt.

## Cách làm việc: 7 cụm tuần tự

Công việc chia thành **Cụm 0 → Cụm 6**. Làm xong một cụm (qua *cổng nghiệm thu*) mới mở cụm sau.
Trong mỗi cụm có 3–4 task độc lập, đã **gán sẵn cho Thành viên 1 (phía Environment) và Thành viên 2 (phía Learning)**:
xem [`docs/PHAN_CONG.md`](docs/PHAN_CONG.md) — mỗi người có danh sách task theo thứ tự, file cần mở, test cần chạy.
Tiến độ ghi ở [`docs/PROGRESS.md`](docs/PROGRESS.md).

| Cụm | Nội dung | Cổng nghiệm thu |
|---|---|---|
| [0](docs/clusters/CUM_0.md) | Ký hợp đồng, golden fixtures, mock | Ký C0–C3, golden F1–F6, FakeEnvironment / FakeEventLog đạt hợp đồng |
| [1](docs/clusters/CUM_1.md) | Mô hình tài nguyên, event heap, workload synthetic, reward | TST01, 02, 12 (đơn vị), W06, D3, TST18-syn, QD1 |
| [2](docs/clusters/CUM_2.md) | Cost/feature, DecisionPoint, Gate + queue, mạng neural | TST03-đv, 04, 07–11, 15, golden, QD3 |
| [3](docs/clusters/CUM_3.md) | Attempt, EventSimulator, clone, rollout/n-step | TST03, 05, 06, 12, 13, 14, 19, 21, 22, chạy hết 1 episode |
| [4](docs/clusters/CUM_4.md) | 4 baseline, chạy baseline, evaluator (IC1) | D2, TST16, TST17, QD3, IC1 |
| [5](docs/clusters/CUM_5.md) | Calibration L_scale, shadow bootstrap, trainer, checkpoint (IC2) | D1, QD2, TST14, TST20, IC2 |
| [6](docs/clusters/CUM_6.md) | Philly, thực nghiệm nhiều seed, sanity IC3, báo cáo | TST18, IC3 |

Tổng quan, phụ thuộc, gợi ý chia đôi: [`docs/CLUSTERS.md`](docs/CLUSTERS.md).

## Bắt đầu

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"              # thêm ".[dev,learning]" khi làm task cần torch (từ T2.4)
pytest -q                            # phải xanh; số skip giảm dần theo cụm
ruff check src tests
python -m gpusched status            # TODO và test skip còn lại của từng cụm
python -m gpusched todo 1            # liệt kê chỗ còn TODO của Cụm 1
```

## Cấu trúc

```
src/gpusched/
  contracts/   C0–C3: config, decision, workload_file, event_log, protocols, formulas, validators... (ĐÃ XONG)
               shared.py = điểm vào nhanh, re-export toàn bộ hợp đồng
  sim/         models, events, cost, observations, queue, attempt, simulator        ┐ phía Environment
  baselines/   base (adapter đã viết), policies (4 baseline)                           │ không import
  calibration/ random_valid (L_scale)                                                ┘ phía Learning
  learning/    fake_environment, rewards, networks, masking, rollout, shadow, trainer, checkpoint ┐ phía Learning
  workload/    synthetic, cpu_ram, build (CLI), philly                                             │ không import
  eval/        fake_event_log, metrics, evaluator, diagnostics                                     ┘ phía Environment
  experiments/ run_baselines, run_marl (ghép hai phía)
tests/         cùng cấu trúc; tests/contracts đã xanh; mỗi test skip ghi "Cum x - Tx.y - mã TST"
configs/v1_default.json   sinh từ contracts/config.py (python scripts/generate_default_config.py)
docs/          CLUSTERS, clusters/CUM_0..6, PROGRESS, DECISIONS, NEEDS-SIGNOFF, TEST_MATRIX, CONTRACT_CHANGELOG, spec/
```

## Ba điều cần nhớ

1. Hai phía chỉ giao tiếp qua `contracts/`: C1 Workload File, C2 Decision API, C3 Event Log (xem `CONTRIBUTING.md`).
2. Simulator trả **facts + cost**; Learning tính **reward**. F/ΔF/L/ΔL/C chỉ có một cài đặt: `contracts/formulas.py`.
3. Trước khi train hoặc eval thật phải gọi `cfg.require_ready_for_training()`, tức là L_scale đã calibrate và hệ số reward đã ký.

Cẩm nang đồng đội V1 vẫn dùng được cho phần thuật toán (phiếu A1–B4). Bảng đối chiếu phiếu ↔ task nằm trong `docs/CLUSTERS.md`.
