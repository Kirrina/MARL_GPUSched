# Ma trận test → cụm / task

Test đang `skip` mang lý do dạng `"Cum x - Tx.y - MÃ: chua lam"`. Khi làm xong task, bỏ `skip` và viết test **thật**.

| Mã | Ý nghĩa (spec mục 9) | Cụm / Task | File |
|---|---|---|---|
| contracts, config, formulas, v1.1 | Hợp đồng, công thức, ví dụ cẩm nang | Đã xong | `tests/contracts/` |
| ranh giới import | Environment ↔ Learning | Đã xong | `tests/test_import_boundaries.py` |
| IC0 | FakeEnvironment, FakeEventLog | 0 · T0.3, T0.4 | `tests/learning/test_fake_environment.py`, `tests/eval/test_fake_event_log.py` |
| GOLDEN | F1–F6 tính tay | 0 · T0.2 (dữ liệu), 2 · T2.2 (so khớp) | `tests/contracts/test_golden_observations.py`, `tests/sim/test_observations.py` |
| TST01, TST02 | Bảo toàn tài nguyên; một job một node | 1 · T1.1 | `tests/sim/test_models.py` |
| TST12 | Release đúng t_alloc + duration; thứ tự cùng timestamp | 1 · T1.2 (đơn vị), 3 · T3.2 (tích hợp) | `tests/sim/test_events.py`, `test_simulator.py` |
| W06, D3, TST18-syn | Offered load, CPU/RAM, tái lập | 1 · T1.3 | `tests/workload/test_synthetic.py` |
| QD1 | Reward từ facts | 1 · T1.4 | `tests/learning/test_rewards.py` |
| TST07, TST08, QD3 | Cost, sentinel, blocking | 2 · T2.1 | `tests/sim/test_cost.py` |
| TST04 | Management mask đủ K | 2 · T2.2 | `tests/sim/test_observations.py` |
| TST03, TST09–TST11 | Gate, sweep, lock, UNSCHEDULABLE | 2 · T2.3 (đơn vị), 3 · T3.2 (TST03 tích hợp) | `tests/sim/test_queue.py`, `test_simulator.py` |
| TST15 | 4 encoder độc lập, shared Cluster weights | 2 · T2.4 | `tests/learning/test_networks.py` |
| TST05, TST06, TST19 | Cluster mask, forward bound, requeue dormant | 3 · T3.1 | `tests/sim/test_attempt.py` |
| EPISODE | Chạy hết một episode | 3 · T3.2 | `tests/sim/test_simulator.py` |
| TST21, TST22 | Clone contract, shadow không ghi log | 3 · T3.3 | `tests/sim/test_simulator.py` |
| TST13, TST14 | Rollout, discount hỗn hợp, terminal | 3 · T3.4 (fake), 5 · T5.2/T5.3 (thật) | `tests/learning/test_rollout.py`, `test_shadow.py` |
| D2, TST16 | Tie-break, cùng queue/workload | 4 · T4.1 | `tests/baselines/test_policies.py` |
| TST17, QD3 pooled | p_eval độc lập scheduler | 4 · T4.3 | `tests/eval/test_metrics.py` |
| IC1 | Mạng trên C2 thật, evaluator đọc log thật | 4 · T4.4 | `tests/integration/test_ic1.py` |
| D1 | L_scale tái lập, chỉ từ train | 5 · T5.1 | `tests/calibration/test_random_valid.py` |
| QD2 | Shadow không chạm sim thật | 5 · T5.2 | `tests/learning/test_shadow.py` |
| TST20 | Checkpoint + argmax tái lập | 5 · T5.4 | `tests/learning/test_checkpoint.py` |
| IC2 | Một episode train end-to-end | 5 · T5.3 | `tests/integration/test_ic2.py` |
| TST18 | Philly: lọc, không clamp | 6 · T6.1 | `tests/workload/test_philly.py` |
