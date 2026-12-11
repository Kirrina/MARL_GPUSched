# Báo cáo thực nghiệm T6: workload, công thức và kết quả

**Ngày lập:** 11-12-2026  
**Nguồn số liệu:** artifacts hiện có trong workspace; không chạy lại train hoặc mô phỏng khi lập báo cáo này.  
**Config đánh giá:** **configs/v1_calibrated_philly_pooled.json**  
**Config hash dùng ghép MARL và baseline:** **afbb20290633f3de**  
**Mã hợp đồng log:** **1.1.0**

## 1. Tóm tắt

Lượt thực nghiệm dùng một hệ thống gồm 3 cluster, mỗi cluster có 4 node; mỗi node có 4 GPU, 16 CPU core và 64 GiB RAM. Tổng cộng hệ thống có 12 node và 48 GPU.

MARL được huấn luyện 10 episode trên ba profile mixed, với 3 policy seed (0, 1, 2). Mỗi episode có 47.732 job và tải mục tiêu 65%. Validation gồm 9 workload (3 profile × 3 mức tải). Test dùng 3 workload Philly tại tải mục tiêu 40%, 65%, 85% và một GPU-heavy stress workload ở 85%. Baseline được chạy trên đúng các workload test và cùng config hash, với 5 seed (config bắt đầu từ seed 3, nên baseline dùng seed 3–7).

Kết quả chính:

- Tỷ lệ cấp phát của MARL là 100%, unschedulable bằng 0 và cả 4.957 job hoàn tất ở cả bốn test workload.
- MARL đạt F_eval thấp hơn Best Fit ở tải Philly 65%: 0,7846 so với 0,9019.
- MARL có F_eval cao hơn Best Fit ở Philly 40%, Philly 85% và stress GPU-heavy.
- Load imbalance L của MARL thấp hơn Best Fit ở cả bốn workload.

## 2. Dữ liệu và cách tạo workload

### 2.1 Trace Philly và chronological split

Trace được preprocessing thành 75.579 job Philly hợp lệ từ 117.325 record đầu vào. Có 41.746 record bị loại:

| Lý do loại | Số record |
| --- | ---: |
| Không thành công | 32.967 |
| Không đúng một attempt | 6.888 |
| GPU request không thuộc {1, 2, 4} | 1.038 |
| Không phải một node | 846 |
| Chi tiết node không hợp lệ | 4 |
| Timestamp thiếu hoặc không hợp lệ | 2 |
| End không sau start | 1 |
| **Tổng** | **41.746** |

Các job được sắp theo arrival rồi chia theo thời gian với tỷ lệ 70%/15%/15%:

| Split | Số job | Nội dung |
| --- | ---: | --- |
| Train | 62.885 | Nguồn duration và phân bố GPU cho profile mixed |
| Validation | 7.737 | Split Philly nguyên thủy; không dùng trực tiếp làm 9 mixed validation workload |
| Test | 4.957 | Nguồn của ba Philly test workload |

Các tỷ lệ 70%/15%/15% là tỷ lệ chia khoảng thời gian arrival, không phải tỷ lệ đếm job. Trace có mật độ arrival khác nhau theo thời gian nên số job thực tế trong bảng không theo tỷ lệ 70%/15%/15%.

Preprocessing giữ nguyên duration, đưa arrival về mốc đầu trace và không clamp GPU request. CPU và RAM không có trong trace theo từng job nên được lấy theo giả định cấu hình: CPU từ {1, 2, 4, 8}, RAM từ {4, 8, 16, 32} GiB, độc lập với GPU demand. Không có job synthetic_fill trong C1 này.

### 2.2 Workload huấn luyện mixed

Mỗi episode train được sinh mới, nhưng runtime được lấy có hoàn lại từ duration của Philly train. Arrival được sinh theo tiến trình exponential rồi co giãn để đạt offered load mục tiêu; do đó các profile synthetic ở đây không đồng nghĩa với runtime synthetic 3 giây. Cả ba profile đều ghi runtime_source là philly_train_trace.

| Profile | Episode | Xác suất GPU request (1, 2, 4) | Số job/episode | Offered load |
| --- | --- | --- | ---: | ---: |
| philly_like | 0, 3, 6, 9 | Theo phân bố GPU của Philly train; xấp xỉ 96,7% / 1,9% / 1,4% | 47.732 | 0,65 |
| synthetic_balanced | 1, 4, 7 | (1/3, 1/3, 1/3) | 47.732 | 0,65 |
| gpu_heavy | 2, 5, 8 | (0,40, 0,30, 0,30) | 47.732 | 0,65 |

Thứ tự profile lặp lại mỗi ba episode: Philly-like, balanced, GPU-heavy. GPU request cụ thể trong từng episode được lấy mẫu; số đếm và workload hash từng episode có trong [episode manifest](../../results/t6_2_profile_mix_shared/inputs/train_episodes/episode_manifest.json) khi chạy trên máy tạo kết quả. Trong artifacts hiện tại, seed workload bắt đầu ở 100000 và tăng một cho mỗi episode.

Các workload homogeneous GPU-1/GPU-2/GPU-4 được tạo trong bộ T6.2 cũ không nằm trong episode manifest mixed này và không được dùng trong lượt train đang báo cáo.

Chi tiết từng workload train (GPU counts theo thứ tự 1 / 2 / 4):

| Episode | Profile | GPU counts | Hash |
| ---: | --- | --- | --- |
| 0 | philly_like | 46.154 / 912 / 666 | d729d81bdfc571eb97c3b6ede744190f0a8633e74b4ee55593a797228ddc8952 |
| 1 | synthetic_balanced | 15.754 / 15.906 / 16.072 | ec26fb8abd3d1f32b3a0773d084d0d3f51d4f270af52533c56d0bf909f491dd7 |
| 2 | gpu_heavy | 19.173 / 14.280 / 14.279 | d548bc9f11e77a640c6789a510179d12e55cf011be445107c266721669d6fa3e |
| 3 | philly_like | 46.101 / 930 / 701 | df8ad7b4f6b53c499d7bb2f4f1304f9474b145d9c2009d353a989f7800d629b8 |
| 4 | synthetic_balanced | 15.633 / 16.173 / 15.926 | 26a6056abde88b742f39b8dee876d1881f713afca39f38f233b948aced1e4dcf |
| 5 | gpu_heavy | 19.081 / 14.345 / 14.306 | cefb64664dffd3db22fb3621016faf0e28ebe7e00e7fad47a996ea2f9bbade65 |
| 6 | philly_like | 46.225 / 875 / 632 | 66ea40e25b2b7620c617059a81b5ae3ef9cdf1f766de8b615d484477a39ff0df |
| 7 | synthetic_balanced | 15.952 / 15.971 / 15.809 | 72b22c298a71620ae9de39c7f496d76cdf85de64c86395bc325c3c07155ed0a8 |
| 8 | gpu_heavy | 19.147 / 14.219 / 14.366 | 566b1b1166b422b63777d39c32217b705629fb2c443b9ffcaa90e771ba140255 |
| 9 | philly_like | 46.106 / 975 / 651 | fd933b61e8a693ad28a280dea0ec7c64da16c82fc0105e301174956fd05da562 |

### 2.3 Validation

Validation có 9 workload, mỗi workload 5.000 job: một workload cho mỗi tổ hợp profile và offered load. Mức tải là 0,40, 0,65 và 0,85. Các profile và workload hash:

| Profile | Load | Workload ID | Workload hash |
| --- | ---: | --- | --- |
| philly_like | 0,40 | t6_2_val_philly_like_load_040 | abc241f56c9b805bb813f05dcd84f6bc672b89517c757ed433bf8e0236ac8331 |
| philly_like | 0,65 | t6_2_val_philly_like_load_065 | 83db9e7e88c1778f3199f7a07baf79a0282cd8554c5b8500e7481ac310d01ce7 |
| philly_like | 0,85 | t6_2_val_philly_like_load_085 | 06f9dc36315dedda35c8feed6cf6f74ce1c4862909a0d0d89b431df7d0a0c6cb |
| synthetic_balanced | 0,40 | t6_2_val_synthetic_balanced_load_040 | 64951a557c6c9a8d531744dcd85d35a0b134c966c1a9e369dfe05b6f2817bb33 |
| synthetic_balanced | 0,65 | t6_2_val_synthetic_balanced_load_065 | a038c0c1d759142b4e51c5ff3a7b6cff385ad163b558ef005c416785643fcf1b |
| synthetic_balanced | 0,85 | t6_2_val_synthetic_balanced_load_085 | db4d1d064fe77a0c7d8cd3a4aa1c9795246f400e84d222692fe6309c00ed3e84 |
| gpu_heavy | 0,40 | t6_2_val_gpu_heavy_load_040 | 21cbad71a3a6fa292237e458cf923b2afd659c1bedb6272f23e8b5886e947001 |
| gpu_heavy | 0,65 | t6_2_val_gpu_heavy_load_065 | 33fcfbf10e3c0624b5d56f31b89bdb045962f08c336614b5cefd44eaa063c2a5 |
| gpu_heavy | 0,85 | t6_2_val_gpu_heavy_load_085 | 5f981038b5ea769ecdebf7a702c716463a9c21d31e238dce03d1e52e845717a8 |

Runtime ở cả ba profile validation cũng được lấy từ duration của Philly train. Các workload validation được dùng để chọn checkpoint, không phải test.

### 2.4 Test workload và offered load

Ba Philly test workload cùng lấy 4.957 job từ chronological test split. Vì vậy, GPU demand counts giống nhau; script chỉ co giãn arrival để đặt tải, không co giãn duration:

| Test workload | Offered load mục tiêu | GPU demand counts: 1 / 2 / 4 | Arrival scale | Duration co giãn? | Hash |
| --- | ---: | --- | ---: | --- | --- |
| philly_test_load_040 | 0,40 | 4.774 / 123 / 60 | 1,597290 | Không | c6b4bbed46c261a553f4e480f0473700320285c8b7b9d8dbd65f281c234f5ae6 |
| philly_test_load_065 | 0,65 | 4.774 / 123 / 60 | 0,982948 | Không | 52122377601ee8f9983a0608835fd2334a71682a886ba696d68a427bc0884f00 |
| philly_test_load_085 | 0,85 | 4.774 / 123 / 60 | 0,751666 | Không | 414505ff0f4655b70590f31f7c50cf18a19ee3fbab22fd5a22ffd61225bd5fa3 |
| stress_mixed_gpu_heavy_085 | 0,85 | 475 / 1.004 / 3.478 | — | Runtime 3 giây/job | 09c21875415ae8d2b1aace590178a99ac6022dfe2a70ed6c76b9b561554ceace |

Stress profile có xác suất GPU demand (0,10, 0,20, 0,70), là workload synthetic test-only; nó không được dùng train. Các test workload Philly có runtime từ trace, còn stress workload dùng duration synthetic 3 giây/job. Vì vậy stress và Philly có cùng nhãn offered load nhưng áp lực thời gian/runtime khác nhau.

### 2.5 Offered load là gì?

Với workload trace, tải GPU thực nghiệm trước khi co giãn được tính:

$$
\rho_{emp} =
\frac{\sum_j G_j T_j}
{G_{total}(t_{last\ arrival}-t_{first\ arrival})}
$$

Trong đó $G_j$ là GPU request, $T_j$ là duration và $G_{total}=48$. Arrival được đổi thành:

$$
t'_j=(t_j-t_{first})\frac{\rho_{emp}}{\rho_{target}}
$$

Duration giữ nguyên, nên khoảng thời gian arrival dài ra khi target load thấp hơn tải gốc và ngắn lại khi target load cao hơn. Offered load là chỉ tiêu tạo workload; nó không nhất thiết bằng GPU utilization đo được trong một lần mô phỏng hữu hạn.

Với bộ sinh synthetic, khoảng arrival ban đầu được lấy theo phân bố exponential với rate:

$$
\lambda_a=\frac{\rho G_{total}}{\mathbb{E}[G T]},
\qquad
\mathbb{E}[G T]=\sum_d p_d d\,\mathbb{E}[T]
$$

Trong mixed train/validation, bước sinh ban đầu dùng GPU probabilities của profile; sau đó duration được thay bằng mẫu runtime Philly và arrival được rescale lại bằng tổng GPU-seconds thực tế của các job.

## 3. Công thức của bộ lập lịch và metric

Ký hiệu GPU demand $D\in\{1,2,4\}$. $p_d$ là xác suất demand $d$, $r$ là GPU còn trống trên một node; mỗi node có 4 GPU.

### 3.1 Cập nhật phân bố demand

Khi job có GPU demand $d_j$ đến, EMA cập nhật:

$$
p_d \leftarrow (1-\alpha)p_d + \alpha\mathbf{1}(d=d_j)
$$

Config hiện tại dùng $\alpha=0,05$ và $p_{init}=(1/3,1/3,1/3)$. Phân bố queue $p^Q$ là tần suất GPU demand trong queue; nếu queue rỗng thì $\tilde p=p$. Nếu queue không rỗng:

$$
\tilde p_d=\frac{p_d+\lambda_Qp^Q_d}{1+\lambda_Q}
$$

Config dùng $\lambda_Q=1$. Cost ở thời điểm ra quyết định dùng phân bố đã trộn; evaluator tạo chuỗi $p_{eval}$ chỉ từ arrival của workload để cùng workload có cùng chuỗi demand reference giữa các policy.

### 3.2 Fragmentation và chi phí GPU

Fragmentation của node có $r$ GPU trống:

$$
F(r)=r\,P(D>r)=r\sum_{d>r}\tilde p_d
$$

Mức thay đổi khi đặt job có $G_j$ GPU:

$$
\Delta F=F(r-G_j)-F(r)
$$

Giá trị âm nghĩa là fragmentation giảm. Cost sử dụng giá trị chuẩn hóa:

$$
\widehat{\Delta F}=
\frac{\Delta F}{\max(F_{max},\epsilon_F)},\qquad
F_{max}=\max_{0\le r\le 4}F(r)
$$

Metric $F_{eval}$ của toàn cluster là tổng fragmentation trên 12 node, không phải trung bình trên node:

$$
F_{eval}(t)=\sum_{n=1}^{12}F(r_n(t))
$$

Feature fragmentation chuẩn hóa cho một cluster có $M$ node là:

$$
F_i=\frac{\sum_{n=1}^{M}F(r_n)}
{M\max(F_{max},\epsilon_F)}
$$

### 3.3 Load imbalance và placement cost

Utilization của cluster $i$ là $u_i=1-\frac{\text{GPU free}_i}{16}$. Với $K=3$ cluster:

$$
L(u_1,\ldots,u_K)=
\frac{1}{K}\sum_{i=1}^{K}(u_i-\bar u)^2,
\quad \bar u=\frac{1}{K}\sum_i u_i
$$

Placement tại cluster $i$ làm thay đổi $\Delta L=L_{after}-L_{before}$. Giá trị chuẩn hóa và clip:

$$
\widehat{\Delta L}=
\operatorname{clip}\left(
\frac{\Delta L}{\max(L_{scale},\epsilon_L)},-1,1
\right)
$$

Chi phí placement mà simulator tính và các policy đọc chung:

$$
C_{i,n}=(1-w)\widehat{\Delta F}_{i,n}
+w\widehat{\Delta L}_{i}
$$

Config dùng $w=0,2$, $L_{scale}=0,0138888889$, $\epsilon_F=\epsilon_L=10^{-8}$. Calibration $L_{scale}$ lấy Q95 của $|\Delta L|$ bằng Random Valid trên các cửa sổ thời gian pooled từ bốn profile Philly đã calibration (mixed và homogeneous GPU-1/2/4); config ghi 32.000 mẫu, seed 3 và clip rate 0,0040625 (0,40625%).

### 3.4 Reward của các agent

Với lần cấp phát thành công:

$$
R_C=-C_{i,n}
$$

cho agent cluster, và:

$$
R_M=-C_{final}-\lambda_M
\mathbf{1}(i_{final}\ne i_{initial})
$$

cho management agent. Config dùng $\lambda_M=0,5$.

Khi forward lần thứ $m$:

$$
R_{forward}=
\begin{cases}
-\beta(b^{m-1}-1), & \text{forward bắt buộc},\\
-\beta b^{m-1}, & \text{forward chủ động}.
\end{cases}
$$

Config dùng $\beta=0,05$, $b=2$, $\gamma_{global}=0,97$, $\gamma_{job}=1$. Các penalty requeue $-\rho$ và $-\rho_M$ có giá trị cấu hình 0,5 nhưng đang dormant trong V1, không cộng vào reward hiện tại. Đây là reward theo implementation hiện tại; nó không phải regret-to-global-optimum.

Return A2C chiết khấu giữa các macro-step theo:

$$
G_t=\sum_{k=0}^{H-1}\gamma_{global}^{k}R_{t+k},
\qquad H=16
$$

Trong một job, $\gamma_{job}=1$ nên không chiết khấu giữa các quyết định thuộc cùng lượt xử lý job.

### 3.5 Metric được báo cáo

Các state metric được tích phân theo thời gian mô phỏng rồi chia cho thời lượng episode $T$:

$$
\bar X=\frac{1}{T}\int_0^T X(t)\,dt
$$

Vì vậy $F_{eval}$, B4, L và GPU utilization là time average theo khoảng giữa các event, không phải trung bình theo số event.

B4 đo phần GPU trống nằm trên các node đang bị phân mảnh:

$$
B4=\frac{\sum_n r_n\mathbf{1}(0<r_n<4)}
{\sum_n r_n+\epsilon_B}
$$

P95 waiting dùng nearest-rank: sắp xếp $n$ thời gian chờ rồi lấy phần tử ở hạng $\lceil0,95n\rceil$. Chẩn đoán CPU/RAM blocking pooled là:

$$
R_{block}=\frac{\sum N_{blocked}}{\sum N_G}
$$

Trong đó $N_G$ đếm node còn đủ GPU cho job; $N_{blocked}$ đếm node trong $N_G$ nhưng thiếu CPU hoặc RAM. Các bản ghi có $N_G=0$ không vào mẫu số. Đây là chẩn đoán tài nguyên, không tham gia eligibility hay reward.

Waiting của job là thời gian từ arrival đến allocation thành công; báo cáo mean và nearest-rank p95. Tỷ lệ cấp phát thành công bằng số job được allocate chia cho tổng số job. Unschedulable và completed được đếm theo job ID. Forward rate là số event forward chia số lần select cluster.

## 4. Train và chọn checkpoint

Config train có 10 episode, batch macro-step 128, n-step horizon 16, actor learning rate $3\times10^{-4}$, critic learning rate $10^{-3}$, value coefficient 0,5 và entropy coefficient 0,01. Device trong config là CUDA.

Ba lượt train dùng policy seed 0, 1, 2; mỗi seed có checkpoint riêng. Policy test chạy argmax trên action hợp lệ. Checkpoint được chọn bằng validation theo quy tắc:

1. Trong từng profile, lấy trung bình F của ba workload MARL rồi chia cho trung bình Best Fit của ba workload. Sau đó lấy trung bình đều ba tỷ lệ profile:

   $$
   Score=\frac{1}{3}\sum_{p\in\{philly\_like,balanced,gpu\_heavy\}}
   \frac{\overline F_{MARL,p}}{\overline F_{BF,p}+10^{-8}}
   $$
2. Candidate chỉ hợp lệ khi allocation success là 100%, unschedulable bằng 0 và mọi job validation hoàn tất ở cả chín workload.
3. Nếu selection score chênh dưới 0,01, chọn candidate có waiting ratio thấp hơn.
4. Waiting vượt 1,10 lần Best Fit được ghi thành cờ báo cáo, không phải điều kiện loại.

Workload stress không tham gia train hoặc chọn checkpoint.

## 5. Kết quả test

Các hàng MARL là mean ± sample standard deviation qua 3 policy seed. Best Fit là mean qua 5 seed; Best Fit cho cùng số ở các seed vì policy này xác định trên workload cố định. Tất cả so sánh dùng cùng workload hash và config hash.

### 5.1 Fragmentation trên tất cả baseline

F thấp hơn là tốt hơn.

| Workload | Random Valid (5) | First Fit (5) | Best Fit (5) | RR + Best Fit (5) | MARL argmax (3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Philly 40% | 0,3882 ± 0,0113 | 0,2581 | 0,2465 | 0,3036 | 0,2687 ± 0,0316 |
| Philly 65% | 0,8751 ± 0,0436 | 0,7230 | 0,9019 | 0,8062 | 0,7846 ± 0,0447 |
| Philly 85% | 0,6594 ± 0,0308 | 0,6682 | 0,6350 | 0,6422 | 0,6516 ± 0,0574 |
| GPU-heavy stress 85% | 2,3227 ± 0,0376 | 1,8112 | 1,7022 | 2,2042 | 1,7624 ± 0,0589 |

### 5.2 MARL so với Best Fit

| Workload | F MARL | F Best Fit | F ratio | L MARL | L Best Fit | B4 MARL | B4 Best Fit | Waiting mean MARL / BF (s) | Waiting p95 MARL / BF (s) | Forward rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Philly 40% | 0,2687 ± 0,0316 | 0,2465 | 1,090 | 0,00609 | 0,01841 | 0,4880 | 0,4725 | 163.789 / 148.121 | 392.868 / 359.820 | 1,51% |
| Philly 65% | 0,7846 ± 0,0447 | 0,9019 | 0,870 | 0,00700 | 0,01110 | 0,8128 | 0,8795 | 239.643 / 277.244 | 474.168 / 526.290 | 0,87% |
| Philly 85% | 0,6516 ± 0,0574 | 0,6350 | 1,026 | 0,00887 | 0,00920 | 0,9265 | 0,9149 | 294.052 / 318.790 | 518.173 / 566.224 | 0,69% |
| GPU-heavy stress 85% | 1,7624 ± 0,0589 | 1,7022 | 1,035 | 0,01051 | 0,02526 | 0,5262 | 0,5161 | 0,36 / 0,35 | 1,58 / 1,51 | 0,34% |

Ở cả bốn workload, MARL cấp phát đủ 100% job, hoàn tất 4.957/4.957 job và không ghi nhận unschedulable. Kết quả cho thấy MARL có lợi thế F ở tải Philly 65%, nhưng chưa vượt Best Fit về F ở ba workload còn lại. L thấp hơn Best Fit trên cả bốn workload; điều đó không đồng nghĩa fragmentation cũng thấp hơn.

Waiting Philly được tính bằng giây trên runtime trace có thời lượng dài; stress dùng runtime tổng hợp 3 giây/job. Không nên so trị tuyệt đối giữa các cột Philly và stress như thể chúng có cùng thang thời gian.

### 5.3 Đồ thị hiện có

Mỗi hình so MARL với các baseline trên đúng workload/hash và hiển thị các metric đánh giá:

![Philly offered load 40%](../../results/t6_2_profile_mix_selected_3seed/plots/philly_test_load_040_load_04_png.png)

![Philly offered load 65%](../../results/t6_2_profile_mix_selected_3seed/plots/philly_test_load_065_load_065_png.png)

![Philly offered load 85%](../../results/t6_2_profile_mix_selected_3seed/plots/philly_test_load_085_load_085_png.png)

![GPU-heavy stress offered load 85%](../../results/t6_2_profile_mix_selected_3seed/plots/stress_mixed_gpu_heavy_085_load_085_png.png)

## 6. Hash và artifact để tái lập

| Artifact | Đường dẫn |
| --- | --- |
| Config và calibration | [v1_calibrated_philly_pooled.json](../../configs/v1_calibrated_philly_pooled.json) |
| C1 Philly sau preprocessing | [philly_c1.json](../../workloads/philly/philly_c1.json) |
| Mixed episode manifest | [episode_manifest.json](../../results/t6_2_profile_mix_shared/inputs/train_episodes/episode_manifest.json) |
| Mixed validation manifest | [validation_manifest.json](../../results/t6_2_profile_mix_shared/inputs/validation/validation_manifest.json) |
| Best Fit validation reference | [best_fit_validation.json](../../results/t6_2_profile_mix_shared/validation_baselines/best_fit_validation.json) |
| MARL + baseline CSV | [combined_metrics.csv](../../results/t6_2_profile_mix_selected_3seed/combined_metrics.csv) |
| Baseline metrics CSV | [metrics.csv](../../results/t6_3_baselines_philly_pooled_full/metrics.csv) |
| Biểu đồ 3 seed | [plots](../../results/t6_2_profile_mix_selected_3seed/plots) |
| Đặc tả T6 | [CUM_6.md](CUM_6.md) |

Trace gốc, workload Philly dẫn xuất, log event và checkpoint được giữ local/ignored, nên các artifact path trong bảng có thể không tồn tại sau khi clone repo. Muốn tái lập, người chạy cần tự cung cấp trace Philly rồi chạy các script build/train theo [manual.md](../../manual.md). Workload hash trong báo cáo giúp xác nhận file sinh ra có đúng cùng nội dung hay không.

## 7. Giới hạn diễn giải

- Ba seed MARL cho biết độ dao động của policy trong cấu hình và workload này; đây chưa phải bằng chứng đủ để khái quát sang mọi workload.
- Có một Philly test slice 4.957 job, được co giãn arrival thành ba mức tải. Ba tải không phải ba mẫu trace độc lập.
- Profile training mixed đổi GPU demand distribution và arrival, nhưng runtime được lấy từ Philly train pool cho cả ba profile. GPU-heavy stress có runtime 3 giây và chỉ dùng test.
- Offered load là tỷ lệ GPU-work theo cửa sổ arrival khi tạo trace; GPU utilization trong evaluator là trung bình theo thời gian đến terminal time. Hai đại lượng có thể khác nhau.
- Các chỉ số fragmentation, B4 và L đo các khía cạnh riêng. Không dùng một chỉ số thay cho toàn bộ hiệu quả scheduler.

## 8. Mã nguồn công thức

- Công thức fragmentation, chuẩn hóa delta, L, cost, B4 và percentile: [formulas.py](../../src/gpusched/contracts/formulas.py)
- Reward của management và cluster agent: [rewards.py](../../src/gpusched/learning/rewards.py)
- Metric time average, waiting và feasibility: [evaluator.py](../../src/gpusched/eval/evaluator.py), [metrics.py](../../src/gpusched/eval/metrics.py)
- Sinh mixed train và validation workload: [build_t6_2_mixed.py](../../scripts/build_t6_2_mixed.py)
- Chọn checkpoint validation mixed: [run_marl.py](../../src/gpusched/experiments/run_marl.py)
