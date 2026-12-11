# Cụm 5 — Calibration, shadow bootstrap, trainer, checkpoint (IC2)

**Mục tiêu:** một episode train end-to-end trên simulator thật, đúng on-policy, với L_scale đã calibrate và
hệ số reward đã ký.
**Phụ thuộc:** Cụm 4. **Trước khi bắt đầu:** cả nhóm ký λ_M, β, b, γ_global (NEEDS-SIGNOFF mục 9) và
đặt `values_signed_off: true` trong config dùng để train.

---

## T5.1 — `calibration/random_valid.py`: L_scale (~1 ngày) · Cẩm nang A6

**Test:** `tests/calibration/test_random_valid.py` (D1).

**Việc phải làm**
- Chạy RandomValid qua EventSimulator trên workload **train** với l_scale tạm 1.0; thu |ΔL| ở mỗi ALLOCATE.
- `l_scale = max(percentile_nearest_rank(|ΔL|, 0.95), epsilon_l)`; ghi config JSON mới với
  `l_scale_origin = "calibrated_random_valid"` cùng workload hash và seed.
- Báo tỉ lệ clip của ΔL̂. Không có mẫu nào thì báo lỗi rõ ràng. Val/test **không** calibrate lại.

---

## T5.2 — `learning/shadow.py`: shadow bootstrap (~2 ngày) · Cẩm nang B3c

**Test:** `tests/learning/test_shadow.py` (QD2, TST14).

**Việc phải làm:** làm theo 4 bước trong docstring.
- Clone sim; lưu hoặc clone RNG sampling.
- Tiến tới MANAGEMENT kế tiếp → V_M; áp action policy k **chỉ trên shadow** → CLUSTER đầu tiên → V_C.
- Gặp Terminal trước khi có observation thì giá trị đó = 0. Huỷ shadow; không sinh transition.

**Xong khi:** fingerprint của sim thật và trạng thái RNG trước/sau bootstrap giống hệt nhau.

---

## T5.3 — `learning/trainer.py` + `eval/diagnostics.py` (~5 ngày) · Cẩm nang B3d

**Test:** `tests/integration/test_ic2.py` (IC2).

**Việc phải làm**
- `__init__`: `cfg.require_ready_for_training()`; tạo 4 mạng; optimizer Actor/Critic riêng; RNG policy riêng; 2 buffer.
- `collect_batch`: chạy vòng C2, tính reward bằng `rewards.py`, đóng trajectory sau ALLOCATE. Batch = N attempt hoàn chỉnh.
- `train_one_update`: collect → (terminal ? 0 : `bootstrap_values`) → n-step/advantage tách riêng M và C → loss
  (actor + c_v·critic − c_e·entropy) → clip grad → update **đồng bộ** cả hai → trả dict diagnostics.
- Diagnostics (EV10): entropy, explained variance, forward rate, tỉ lệ clip ΔL̂, C\*_init so với C_final.
- V1 chỉ có **một** environment. Parallel env thuộc V2+ (R5).

---

## T5.4 — `learning/checkpoint.py` (~1 ngày)

**Test:** `tests/learning/test_checkpoint.py` (TST20).

**Việc phải làm:** lưu 4 mạng, optimizer, policy version, seeds + trạng thái RNG, config snapshot, workload hash,
L_scale + origin, metric validation, `CONTRACT_VERSION`. Có hai bản `latest` và `best`; `best` chỉ chọn theo
**validation**. Nạp lại rồi chạy argmax phải ra hành động giống hệt.
