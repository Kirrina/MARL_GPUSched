# Cụm 6 — Philly, thực nghiệm, sanity IC3, báo cáo

**Mục tiêu:** có số liệu đáng tin: cùng workload, nhiều seed, chọn trên validation, báo trên test.
**Phụ thuộc:** Cụm 5. T6.1 có thể bắt đầu sớm hơn (chỉ cần Cụm 1) nếu có người rảnh.

---

## T6.1 — `workload/philly.py` (~3 ngày) · Cẩm nang B1.2 · D4

**Test:** `tests/workload/test_philly.py` (TST18).

**Việc phải làm**
- `inspect_trace_schema`: báo cáo cột và trường **thật** của file trace. Không đoán tên cột.
- `preprocess_philly` chỉ giữ job thoả cả bốn điều kiện: successful, một attempt, single-node, GPU ∈ {1, 2, 4} với end > start.
  Loại (không clamp) job > 4 GPU, GPU = 3 và GPU phân số; ghi `filter_stats` theo từng lý do.
- arrival = (submit − min_submit) / `trace_time_scale`; duration = end − start, **giữ nguyên**.
- CPU/RAM sinh theo `cpu_ram.py` và ghi rõ đây là giả định. Thiếu job thì thêm `synthetic_fill` (duration 3 s) và báo tỉ lệ pha trộn.

**Lưu ý:** chưa có evidence schema thật thì không được claim bất kỳ kết quả Philly nào.

---

## T6.2 — `experiments/run_marl.py` (~2 ngày)

Train trên split train → chọn `best` theo validation → eval argmax trên test ở 40/65/85% offered load, ≥ 5 seed.
Ghi Event Log + checkpoint + config snapshot.

## T6.3 — Baseline nhiều seed + biểu đồ (~2 ngày)

Dùng lại `run_baselines.py` trên cùng các file C1 (cùng hash). Vẽ biểu đồ có nhãn "offered load" và khoảng dao động
giữa các seed.

## T6.4 — Sanity IC3 + viết kết quả (cả nhóm, ~2 ngày)

- So MARL với Random Valid trên workload dễ trước. Nếu chưa thắng thì rà theo thứ tự: reward timing, mask, γ_global,
  L_scale, p_eval, shape, stale transition. **Chưa** tune vội.
- Báo đúng kết quả dù thắng hay thua. Ghi rõ số liệu từ synthetic hay Philly, kèm hash, seed, config hash.
