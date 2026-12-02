# Các quyết định đã chốt

Đây là nguồn tra cứu nhanh; chi tiết nằm trong spec (`docs/spec/`) và `CONTRACT_CHANGELOG.md`.
Khi có mâu thuẫn, thứ tự ưu tiên là: spec > file này > CHANGELOG > code `contracts/` > Cẩm nang đồng đội.

## Quyết định thiết kế D1–D6

| Mã | Nội dung | Nơi thể hiện trong code |
|---|---|---|
| D1 | L_scale lấy từ Config; calibrate bằng Q95\|ΔL\| khi chạy Random Valid trên **train**, cố định cho val/test. 1.0 chỉ là placeholder cho unit test | `FragmentationConfig.l_scale`, `l_scale_origin`, `require_calibrated()`; T5.1 |
| D2 | Best Fit hoà thì chọn (cluster_id, node_id) nhỏ nhất; con trỏ RR chỉ cập nhật ở SELECT_CLUSTER | T4.1 |
| D3 | CPU đều trên {1,2,4,8} core, RAM đều trên {4,8,16,32} GiB, độc lập với GPU; node 16 CPU / 64 GiB | `WorkloadConfig`; T1.3 |
| D4 | Philly: chưa xác minh schema / số job sau lọc. Không claim kết quả trước khi có evidence | T6.1 |
| D5 | `max_defer` = 5, N = 500 job/episode, α = 0.05, λ_Q = 1.0 | `EnvironmentConfig`, `FragmentationConfig` |
| D6 | Synthetic: duration = 3.0 s. Philly giữ runtime thật (end − start) | `WorkloadConfig` |

## Ba quyết định tích hợp

| Mã | Nội dung |
|---|---|
| QD1 | Simulator trả **facts + cost**; Learning tính **reward**. F/ΔF/L/ΔL/C chỉ có một cài đặt (`contracts/formulas.py`) |
| QD2 | Bootstrap cuối batch dùng **shadow clone** của simulator (kể cả RNG); shadow không ghi log, không sinh transition |
| QD3 | `n_g` / `n_blocked` / `cpu_ram_blocked_ratio` ghi trên DEFER và SELECT_CLUSTER; ratio = None khi n_g = 0. Chỉ để chẩn đoán. Chỉ số tổng hợp chính là pooled Σn_blocked / Σn_g |

## Quyết định tổ chức (25/11/2026)

| Mã | Nội dung |
|---|---|
| O1 | Package tên `gpusched`, khớp Cẩm nang đồng đội và báo cáo "Nội dung sơ lược" |
| O2 | Việc chia theo 7 cụm tuần tự (Cụm 0–6), task tự nhận, không cố định người theo luồng A/B. Ranh giới import Environment/Learning vẫn giữ vì lý do kiến trúc |
| O3 | Hợp đồng 1.1.0: sentinel C\* = 0; validator kiểm MASK02/03/visited; percentile chung; chốt chặn L_scale và hệ số reward trước khi train thật |
| O4 | V1 chỉ dùng một environment. Parallel env / trộn episode (R5) thuộc V2+ |

## Quyết định T0.1 — 02/12/2026

- **C0** — Mặc định 3 cluster × 4 node × 4 GPU, mỗi node có 16 CPU và 64 GiB RAM. Yêu cầu K ≥ 2.
- **C1** — Giữ schema workload và sáu nhãn sub-seed hiện có.
- **C2** — Giữ layout và chuẩn hóa observation. Cluster không có node hợp lệ dùng `c_star=0`, `v_eligible=0`. Cluster Actor xuất logits theo thứ tự `[M ALLOCATE | K FORWARD]`. Action sai mask trả `INVALID`, giữ nguyên state và runner báo `InvalidActionError`.
- **C3** — Ghi `n_g`, `n_blocked` và `cpu_ram_blocked_ratio` ở cả `DEFER` và `SELECT_CLUSTER`. Khi `n_g=0`, ratio là `None`.
- **Phân vị** — V1 dùng nearest-rank 95% cho Q95 của |ΔL| khi calibrate `L_scale` và P95 thời gian chờ. Khi bắt đầu V2, xem lại và quyết định có đổi cách tính hay không.
