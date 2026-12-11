# MARL GPU Scheduling V1 — repo initial

Hierarchical MARL (Management A2C + Shared Cluster A2C) giảm phân mảnh GPU trên hệ thống nhiều cluster.
Đặc tả: [`docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md`](docs/spec/MARL_GPU_Scheduling_Technical_Spec_V1.md).

Chạy demo: [Mở ứng dụng GPU Scheduling Demo](https://marlgpusched-aqrbdztuxrscklqgeedht9.streamlit.app/)
Hiện tại project đã có sẵn policy huấn luyện với seeds 0, 1, 2 để mô phỏng và so sánh trực tiếp trong ứng dụng demo.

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
# Manual: tái tạo workload, train MARL và vẽ kết quả

Hướng dẫn này mô tả pipeline đang dùng cho lượt train mixed-profile 3 seed và cách chạy lại từ đầu. Chạy lệnh tại thư mục gốc repository trong WSL. Dữ liệu Philly, workload sinh ra, log, checkpoint và kết quả nằm local; không đưa các file này lên Git.

## 1. Chuẩn bị WSL và CUDA

Kích hoạt môi trường Python:

~~~
source ~/.venvs/marl-gpu/bin/activate
cd /mnt/d/cloud_project/marl-gpu-scheduling/marl-gpu-scheduling
~~~

Nếu chưa tạo môi trường:

~~~
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/marl-gpu
source ~/.venvs/marl-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[learning,dev]'
~~~

Kiểm tra PyTorch nhìn thấy GPU:

~~~
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
~~~

Config train hiện tại là **configs/v1_calibrated_philly_pooled.json**: 10 episode, thiết bị CUDA, calibration dành cho protocol Philly pooled. Nếu CUDA không khả dụng, không chạy config CUDA nguyên trạng; dùng môi trường có CUDA hoặc tạo config CPU riêng và ghi lại config hash khác.

## 2. Đầu vào Philly

Philly là trace workload có nguồn gốc từ cluster thực. Nó bổ sung cho synthetic workload vốn dễ tái lập và kiểm soát job mix/offered load, nhưng bản thân trace Philly không đại diện cho mọi cluster.

Tải trace từ [MSR Philly traces](https://github.com/msr-fiddle/philly), giải nén và đặt file tại:

~~~
workloads/philly/trace-data/cluster_job_log
~~~

Trace này không cung cấp CPU/RAM đầy đủ theo từng job, nên preprocessing áp dụng giả định cấu hình cho hai loại tài nguyên đó. Bộ lọc giữ job hợp lệ, giữ duration, chuẩn hóa arrival về mốc đầu trace và không clamp GPU demand. Job thiếu chỉ được bù bằng synthetic_fill; workload header lưu thống kê lọc và tỷ lệ nguồn để báo cáo.

Có thể đọc schema trước khi build:

~~~
python -c "import json; from gpusched.workload.philly import inspect_trace_schema; print(json.dumps(inspect_trace_schema('workloads/philly/trace-data/cluster_job_log'), indent=2))"
~~~

Tạo C1, chia trace theo thời gian và sinh các workload Philly trong manifest:

~~~
python scripts/build_philly_t6_2.py
~~~

Đầu ra chính nằm dưới **workloads/philly/t6_2/**, bao gồm train/validation/test, các profile homogeneous train và test Philly ở tải 40%, 65%, 85% cùng stress workload. Script dùng config **configs/v1_calibrated_philly.json** để kiểm tra calibration và manifest. Không sửa file workload sau khi build nếu cần tái lập cùng hash.

## 3. Sinh train episodes mixed và validation

Lượt train mới dùng ba profile trộn: synthetic cân bằng, Philly-like nhiều job 1 GPU và GPU-heavy. Mỗi episode train có workload riêng. Validation gồm 3 workload/profile, tổng cộng 9 workload; script cũng chạy Best Fit để tạo reference dùng khi chọn checkpoint.

Script dùng config **configs/v1_calibrated_philly_pooled.json** và đọc **workloads/philly/t6_2/philly_train.json**. Chạy:

~~~
python scripts/build_t6_2_mixed.py
~~~

Các file được tạo tại:

~~~
results/t6_2_profile_mix_shared/
  inputs/train_episodes/episode_manifest.json
  inputs/train_episodes/episode_000.json ... episode_009.json
  inputs/validation/validation_manifest.json
  inputs/validation/{synthetic_balanced,philly_like,gpu_heavy}/load_*.json
  validation_baselines/best_fit_validation.json
~~~

Thư mục **results/t6_2_profile_mix_shared/** là đầu vào của lượt train, dù nằm dưới results/. Giữ nguyên manifest, các workload và Best Fit reference cùng checkpoint nếu muốn xác minh hoặc tiếp tục đúng lượt chạy trước. Chạy lại builder sẽ ghi lại các file đầu vào này; hãy sao lưu chúng trước nếu cần lưu nguyên bộ đầu vào cũ.

## 4. Train ba seed

Mỗi tiến trình train một seed riêng và phải có --out riêng. Có thể chạy lần lượt; nếu chạy đồng thời, dùng ba terminal riêng và theo dõi GPU/bộ nhớ. Mỗi tiến trình cũng chạy test sau khi train và ghi kết quả vào output của seed đó.

Seed 0:

~~~
python -m gpusched.experiments.run_marl \
  --config configs/v1_calibrated_philly_pooled.json \
  --manifest configs/t6_2_manifest.json \
  --episode-manifest results/t6_2_profile_mix_shared/inputs/train_episodes/episode_manifest.json \
  --validation-manifest results/t6_2_profile_mix_shared/inputs/validation/validation_manifest.json \
  --best-fit-reference results/t6_2_profile_mix_shared/validation_baselines/best_fit_validation.json \
  --out results/t6_2_profile_mix_selected_seed0 \
  --seeds 0
~~~

Seed 1:

~~~
python -m gpusched.experiments.run_marl \
  --config configs/v1_calibrated_philly_pooled.json \
  --manifest configs/t6_2_manifest.json \
  --episode-manifest results/t6_2_profile_mix_shared/inputs/train_episodes/episode_manifest.json \
  --validation-manifest results/t6_2_profile_mix_shared/inputs/validation/validation_manifest.json \
  --best-fit-reference results/t6_2_profile_mix_shared/validation_baselines/best_fit_validation.json \
  --out results/t6_2_profile_mix_selected_seed1 \
  --seeds 1
~~~

Seed 2:

~~~
python -m gpusched.experiments.run_marl \
  --config configs/v1_calibrated_philly_pooled.json \
  --manifest configs/t6_2_manifest.json \
  --episode-manifest results/t6_2_profile_mix_shared/inputs/train_episodes/episode_manifest.json \
  --validation-manifest results/t6_2_profile_mix_shared/inputs/validation/validation_manifest.json \
  --best-fit-reference results/t6_2_profile_mix_shared/validation_baselines/best_fit_validation.json \
  --out results/t6_2_profile_mix_selected_seed2 \
  --seeds 2
~~~

Với mỗi seed, best.pt được chọn dựa trên validation mixed; latest.pt lưu trạng thái ở cuối episode để tiếp tục nếu tiến trình bị ngắt. Khi chạy lại đúng lệnh, chương trình kiểm tra seed, config hash và manifest trong checkpoint rồi tiếp tục từ episode kế tiếp. Nếu bị ngắt giữa episode, episode đó chạy lại từ đầu. Không xóa hoặc đổi tên latest.pt, best.pt, selection_candidates/, config snapshot hay manifest snapshot trong lúc train.

Kết quả test của seed nằm ở **results/t6_2_profile_mix_selected_seedN/test_results.json**. Trước khi gộp, kiểm tra mỗi thư mục có checkpoint và file kết quả của đúng seed, cùng config hash mong muốn. Dùng output directory mới nếu muốn giữ nguyên một lượt train cũ.

## 5. Chạy lại baseline để có dữ liệu so sánh

Nếu đã có baseline đúng workload và cùng config hash, có thể dùng lại file:

~~~
results/t6_3_baselines_philly_pooled_full/metrics.csv
~~~

Để tạo lại baseline trên bốn test workload Philly, chạy:

~~~
python -m gpusched.experiments.run_baselines \
  --config configs/v1_calibrated_philly_pooled.json \
  --workloads \
    workloads/philly/t6_2/test_profiles/philly_load_040.json \
    workloads/philly/t6_2/test_profiles/philly_load_065.json \
    workloads/philly/t6_2/test_profiles/philly_load_085.json \
    workloads/philly/t6_2/test_profiles/stress_mixed_load_085.json \
  --out results/t6_3_baselines_philly_pooled_full/event_logs
~~~

Không truyền --seeds thì chương trình lấy 5 seed baseline theo config. Sau đó tính metrics CSV từ event log:

~~~
python -c "from gpusched.contracts.config import ExperimentConfig; from gpusched.eval.evaluator import evaluate; cfg=ExperimentConfig.load('configs/v1_calibrated_philly_pooled.json'); workloads=['workloads/philly/t6_2/test_profiles/philly_load_040.json','workloads/philly/t6_2/test_profiles/philly_load_065.json','workloads/philly/t6_2/test_profiles/philly_load_085.json','workloads/philly/t6_2/test_profiles/stress_mixed_load_085.json']; evaluate(workloads, 'results/t6_3_baselines_philly_pooled_full/event_logs', cfg, 'results/t6_3_baselines_philly_pooled_full/metrics.csv')"
~~~

Lệnh baseline ghi event logs cho các baseline trong cùng một lần chạy. Đánh giá chỉ đọc log và workload, không chạy lại simulator.

## 6. Gộp MARL với baseline và vẽ đồ thị

Script **scripts/compare_marl_seed.py** hiện lấy ba test_results.json ở các thư mục t6_2_profile_mix_selected_seed0, seed1, seed2, ghép với Best Fit theo workload/hash, in bảng trung bình và độ lệch chuẩn giữa seed, đồng thời ghi:

~~~
results/t6_2_profile_mix_selected_3seed/combined_metrics.csv
~~~

Chạy:

~~~
python scripts/compare_marl_seed.py
~~~

Nếu output của bạn nằm ở thư mục khác, cập nhật danh sách ba đường dẫn test_results.json và đường dẫn baseline ở cuối **scripts/compare_marl_seed.py** trước khi chạy. Không lấy CSV được tạo từ seed/workload khác để vẽ cùng lượt so sánh.

Cài Matplotlib nếu môi trường chưa có:

~~~
python -m pip install matplotlib
~~~

Vẽ các metric trong CSV (gồm fragmentation, B4, load imbalance và waiting):

~~~
python scripts/plot_metrics.py \
  --csv results/t6_2_profile_mix_selected_3seed/combined_metrics.csv \
  --out-dir results/t6_2_profile_mix_selected_3seed/plots
~~~

Mỗi workload/offered load có một ảnh PNG. Đọc cùng bảng CSV để so số liệu và độ dao động; ảnh chỉ trực quan hóa những dòng đã được ghép đúng workload/hash.

## 7. Synthetic workload thay cho Philly

Có thể tạo synthetic workload mà không tải trace:

~~~
python -m gpusched.workload.build \
  --config configs/v1_default.json \
  --kind synthetic \
  --load 0.65 \
  --seed 0 \
  --out workloads/syn_065_s0.json
~~~

Số job lấy từ env.episode_jobs_n trong config; muốn tạo workload lớn hơn, sao chép config sang file mới rồi đổi trường này. Ví dụ tạo 10.000 job:

~~~
cp configs/v1_default.json configs/v1_synthetic_large.json
~~~

Đổi env.episode_jobs_n trong configs/v1_synthetic_large.json thành 10000, rồi chạy:

~~~
python -m gpusched.workload.build \
  --config configs/v1_synthetic_large.json \
  --kind synthetic \
  --load 0.65 \
  --seed 0 \
  --out workloads/syn_065_s0_10k.json
~~~

Đây là lệnh tạo workload để chạy simulator/baseline. Để train MARL trên synthetic, cần tạo riêng episode manifest, validation workloads/reference và calibration từ tập train synthetic; không dùng calibration Philly như thể nó đã được hiệu chuẩn cho synthetic.




