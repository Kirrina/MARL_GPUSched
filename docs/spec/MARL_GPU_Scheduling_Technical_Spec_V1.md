# MARL GPU Scheduling — Technical Specification V1

| | |
|---|---|
| **Phiên bản tài liệu** | V1.1 (bản rà soát từ V1 ngày 09/11/2026) |
| **Ngày cập nhật** | 12/12/2026 |
| **Trạng thái** | V1 design baseline. Các quyết định thiết kế **không đổi** so với bản 09/11/2026; bản này chỉ làm rõ, thống nhất ký hiệu và sửa tham chiếu. Danh sách thay đổi ở [Phụ lục B](#phụ-lục-b-thay-đổi-so-với-bản-09112026). |
| **Mục đích** | Hợp đồng kỹ thuật cho các bước hiện thực simulator → policies → training → evaluation. |
| **Nguồn** | Các quyết định đã xác nhận trong chuỗi review; đối chiếu bản phản biện *Review Technical Design Specification V1* và proposal MARL GPU scheduling. |

**Quy ước trạng thái:**

- **FIXED**: quy tắc V1 đã chốt, thay đổi cần ghi vào `docs/DECISIONS`.
- **TUNE**: giá trị cấu hình thử nghiệm, chưa khóa.
- **DEFER**: ngoài V1.
- **Dormant**: có trong thiết kế nhưng không được kích hoạt ở V1.

**Nguồn chân lý cho giá trị số:** các giá trị TUNE ở mục 8 chỉ là gợi ý. Giá trị đang dùng nằm trong `configs/*.json` và được định danh bằng config hash. Khi spec và config khác nhau, config quyết định kết quả thí nghiệm, spec quyết định hành vi.

**Từ khóa chuẩn:** "PHẢI" = bắt buộc, "KHÔNG ĐƯỢC" = cấm, "NÊN" = khuyến nghị.

## Mục lục

0. [Ký hiệu và thuật ngữ](#0-ký-hiệu-và-thuật-ngữ)
1. [Tóm tắt đặc tả](#1-tóm-tắt-đặc-tả)
2. [Dữ liệu, trạng thái và ràng buộc](#2-dữ-liệu-trạng-thái-và-ràng-buộc)
3. [Cost, workload profile và reward](#3-cost-workload-profile-và-reward)
4. [Kiến trúc hệ thống và API contract](#4-kiến-trúc-hệ-thống-và-api-contract)
5. [Queue lifecycle và state machine](#5-queue-lifecycle-và-scheduling-state-machine)
6. [Training, episode và bootstrap](#6-training-episode-và-bootstrap)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Hyperparameters và configuration](#8-hyperparameters-và-configuration-chưa-khóa-giá-trị)
9. [Acceptance criteria và tests](#9-acceptance-criteria-và-tests)
10. [Trình tự hiện thực](#10-trình-tự-hiện-thực)
11. [V2+ backlog](#11-v2-backlog-và-rủi-ro-hoãn)
12. [Non-goals và tham số chưa khóa](#12-non-goals-và-tham-số-chưa-khóa)
- [Phụ lục A: ánh xạ module sang repo](#phụ-lục-a-ánh-xạ-module-sang-repo-và-metric)
- [Phụ lục B: thay đổi so với bản 09/11/2026](#phụ-lục-b-thay-đổi-so-với-bản-09112026)

## 0. Ký hiệu và thuật ngữ

Mục này gom các ký hiệu dễ nhầm. Ý nghĩa **không đổi** so với bản trước; chỉ được viết ra một chỗ để dễ tra.

| Ký hiệu | Nghĩa | Dễ nhầm với |
|---|---|---|
| $K$ | Số cluster (V1: 3) | — |
| $i$, $n$ | Chỉ số cluster, chỉ số node trong cluster | $n$ trong "n-step" là số bước, không phải node |
| $J$, $G_J$, $T_J$ | Job, số GPU yêu cầu, thời lượng chạy | — |
| $\rho_{offered}$ | Offered GPU load (mục 2.1, W06) | $\rho$, $\rho_M$ ở RWD05 là **hệ số phạt requeue**, không liên quan |
| $\lambda_a$ | Tốc độ arrival (Poisson) | — |
| $\lambda_Q$ | Trọng số queue profile khi trộn phân bố (F03) | $\lambda_M$ là hệ số phạt Management đổi cluster (RWD01) |
| $\alpha$ | Hệ số EMA của phân bố arrival (F01) | — |
| $p_d$, $p^Q_d$, $\tilde p_d$ | Phân bố GPU demand: EMA arrival, trong queue, đã trộn | $p_{eval}$ (mục 7) là phân bố của evaluator độc lập |
| $F(r)$ | Fragmentation của một node còn $r$ GPU trống (F04) | $\bar F_{eval}$ là trung bình theo thời gian do evaluator tính |
| $L(s)$ | Load imbalance giữa các cluster (F08) | $L_{scale}$ là hằng chuẩn hóa (F10) |
| $C_{i,n}$ | Chi phí đặt job vào node $n$ của cluster $i$ (F11) | $C_i^*$ là chi phí tốt nhất trong cluster (F12) |
| $w$ | Trọng số load imbalance trong cost (F11) | — |
| $\beta$, $b$ | Hệ số và cơ số phạt Forward (RWD03–04) | $B_4$ (EV04) là metric, không liên quan $b$ |
| $\gamma_{job}$, $\gamma_g$ | Discount trong một job (=1) và giữa các attempt | `gamma_global` trong config = $\gamma_g$ |
| $v_i^{visited}$, $v_i^{eligible}$ | Hai cờ **khác nhau** của cluster (NN09) | Không được gộp thành một biến $v_i$ |
| Attempt | Một lần lập lịch thực sự cho một job (Gate cho qua) | Gate-only check không phải attempt |
| Macro-step | Một attempt (Management 1 transition + Cluster ≥1 transitions) | Micro-step = một Forward hop |

## 1. Tóm tắt đặc tả

| ID | Thành phần | Đặc tả V1 | Trạng thái |
|---|---|---|---|
| S01 | Bài toán | GPU-centric hierarchical MARL scheduling; cấp phát nguyên GPU độc quyền; mỗi job nằm trên đúng một physical node | FIXED |
| S02 | Objective chính | Giảm workload-aware GPU fragmentation | FIXED |
| S03 | Objective phụ | Giảm GPU load imbalance giữa cluster, trọng số nhỏ hơn | FIXED |
| S04 | Hard constraints | Đủ GPU, CPU, RAM trên cùng một node; GPU không chia sẻ; không split một job | FIXED |
| S05 | Topology | Các cluster nối logic đầy đủ để Forward; node và cluster đồng nhất trong V1 | FIXED |
| S06 | Cấu hình tham chiếu | 3 clusters × 4 nodes × 4 GPUs/node = 48 GPU; CPU 16 cores, RAM 64 GB/node là giá trị xuất phát | TUNE |
| S07 | GPU demand | $G_J\in\mathcal D_G=\{1,2,4\}$ | FIXED |
| S08 | Scheduler | Management Controller Gate + Management A2C + Shared Cluster A2C + Execution Manager | FIXED |
| S09 | Training | CTDE value critics; Management và Cluster là hai policy riêng, hai reward stream, hai on-policy buffer | FIXED |
| S10 | Simulator | Single-environment discrete-event; đơn vị thời gian là giây | FIXED |
| S11 | Evaluation baselines | Chỉ Random Valid, First Fit, Best Fit, RR Cluster + Best Fit (cùng queue policy) | FIXED |
| S12 | Kubernetes | Mục tiêu tích hợp/demo sau khi simulator và policy V1 chạy được; không phải phụ thuộc bắt buộc của lõi RL | Phạm vi delivery |

## 2. Dữ liệu, trạng thái và ràng buộc

| ID | Đối tượng | Trường / Quy tắc | Bất biến |
|---|---|---|---|
| D01 | Node | `cluster_id, node_id, gpu_capacity, gpu_free, cpu_capacity, cpu_free, ram_capacity, ram_free, running_jobs` | Mọi giá trị free nằm trong `[0, capacity]` |
| D02 | Job | `job_id, arrival_time, gpu_req, cpu_req, ram_req, duration, status, defer_count, retry_count` | `gpu_req ∈ {1,2,4}`, `duration > 0` |
| D03 | Eligibility | $eligible(i,n,J)\Leftrightarrow G_{free}\ge G_J \land CPU_{free}\ge CPU_J \land RAM_{free}\ge RAM_J$ | Chỉ được Allocate vào node eligible |
| D04 | Job placement | Một job chiếm tài nguyên trên **một** node cho đến khi hoàn thành | Allocate và release đúng một lần |
| D05 | Queue | FCFS theo thứ tự **được xét**, có tail Requeue; trước `PRIORITY_LOCK` không phải strict head-of-line FCFS | Không có job trùng trong queue |
| D06 | Forward state | `current_cluster, initial_cluster, visited_cluster_ids, forward_count`; reset ở mỗi scheduling attempt | Không quay lại cluster đã visited; $forward\_count\le K-1$ |
| D07 | Execution Manager | Job được Allocate ở $t_a$ sẽ release ở $t_a+T_J$ | Chỉ engine biết `duration`; không đưa duration hay remaining-time vào observation của RL |
| D08 | Time ordering | Tại cùng timestamp: completions → arrivals → đúng một queue sweep | Không retry vô hạn trong cùng timestamp |
| D09 | Queue snapshot | Một sweep chỉ xét các job có trong snapshot đầu sweep, tối đa một lần mỗi job; có thể Allocate **nhiều** job khác nhau trong một sweep | Job vừa Requeue không được xét lại trong sweep đó |

### 2.1 Workloads

| ID | Loại | Quy tắc | Ghi chú |
|---|---|---|---|
| W01 | Synthetic | Poisson arrival tốc độ $\lambda_a$; GPU demand thuộc `{1,2,4}`; duration có thể đặt hằng số $x$ | $x$ là cấu hình thử nghiệm, **không** áp dụng lên Philly |
| W02 | Microsoft Philly | Chỉ lấy job có GPU demand đúng 1/2/4, single-node, timestamp hợp lệ, ưu tiên một successful attempt; `submitted_time` làm arrival tương đối; $T_J=end-start$ | Lọc, không clamp job GPU > 4; ghi tỷ lệ lọc và cách diễn giải attempt |
| W03 | Philly CPU/RAM | CPU/RAM của từng job có thể phải sinh/ánh xạ bổ sung theo một phân bố được công bố | Không tuyên bố đây là CPU/RAM nguyên gốc nếu job log không có |
| W04 | Alibaba PAI | Chỉ dùng **sau** preprocessing tương thích V1; GPU fraction và task-instance không được tự ý làm tròn | Không bắt buộc để V1 đầu tiên chạy được |
| W05 | Arrival scaling | Với trace: $t'_J=(t_J-t_0)/s$, $s>0$; giữ nguyên duration | $s\ne1$ PHẢI ghi rõ là trace-derived time scaling |
| W06 | Offered GPU load | $\rho_{offered}=\lambda_a\mathbb E[G_JT_J]/G_{total}$; cấu hình thử 40%, 65%, 85% | Offered load khác utilization thực tế; KHÔNG retune riêng theo từng scheduler |
| W07 | Test parity | Mọi scheduler chạy cùng arrival, demand, duration, initial resource, controller và queue semantics | Dùng chung workload seed; seed của random policy tách riêng và báo độ dao động |

## 3. Cost, workload profile và reward

### 3.1 Distribution update và fragmentation

| ID | Ký hiệu | Định nghĩa / Quy tắc |
|---|---|---|
| F01 | $p_d(t)$ | Online arrival EMA: $p_d(t+1)=(1-\alpha)p_d(t)+\alpha\mathbf1(G_{new}=d)$. Chỉ cập nhật khi **job mới đến**, không cập nhật khi Requeue |
| F02 | $p^Q_d$ | Phân bố GPU demand trong waiting queue, **loại job đang xét**; nếu queue trống thì fallback về $p$ |
| F03 | $\tilde p_d$ | $(p_d+\lambda_Q p^Q_d)/(1+\lambda_Q)$; chụp snapshot cố định trước và sau một attempt |
| F04 | $F(r)$ | $r\sum_{d\in\{1,2,4\}}\tilde p_d\mathbf1(d>r)$ với $r\in\{0,1,2,3,4\}$ |
| F05 | $\Delta F_{i,n}$ | $F(G_{free,i,n}-G_J)-F(G_{free,i,n})$ |
| F06 | $F_{max}$ | $\max_{r\in\{0,1,2,3,4\}}F(r)$ (cùng snapshot) |
| F07 | $\widehat{\Delta F}$ | $\Delta F/\max(F_{max},\varepsilon_F)$ |
| F08 | $L(s)$ | $K^{-1}\sum_i(u_i-\bar u)^2$; $u_i$ là GPU utilization của cluster $i$ |
| F09 | $\widehat{\Delta L}$ | $\operatorname{clip}((L_{after}-L_{before})/L_{scale},-1,1)$ |
| F10 | $L_{scale}$ | Calibration **một lần** từ $Q_{0.95}(|\Delta L|)$ trên training workload chạy Random Valid; lấy $\max(\cdot,\varepsilon_L)$; cố định trong validation và test |
| F11 | Placement cost | $C_{i,n}=(1-w)\widehat{\Delta F}_{i,n}+w\widehat{\Delta L}_{i,n}$; mặc định thử $w\approx0.2$ |
| F12 | Cluster best | $C_i^*=\min_{n\in\mathcal E_i(J)}C_{i,n}$ khi tập eligible không rỗng |
| F13 | Sentinel | $v_i^{eligible}=\mathbf1(|\mathcal E_i(J)|>0)$; $\bar C_i^*=C_i^*$ nếu hợp lệ, ngược lại `0`. KHÔNG truyền `inf`/`NaN` vào mạng |
| F14 | Cost calculator | Tính các feature deterministic $\Delta F$, $\Delta L$, $C_{i,n}$, $C_i^*$ và dùng lại giữa Management và Cluster; KHÔNG chia sẻ learned embedding |

**Giới hạn đã biết (V1):** $F_{max}$ thay đổi theo EMA nên chuẩn hóa cost không bảo đảm telescoping qua nhiều job. Đây là giới hạn chấp nhận được của V1; KHÔNG tự thay bằng F-scale cố định.

### 3.2 Reward stream

| ID | Decision | Reward V1 |
|---|---|---|
| RWD01 | Management, sau Allocate cuối | $R_M=-C_{i_{final},n_{final}}-\lambda_M\mathbf1(i_{final}\ne i_{init})$ |
| RWD02 | Cluster Allocate | $R_C^{alloc}=-C_{i,n}$ (cost tuyệt đối, KHÔNG dùng $C_i^*$ làm reward) |
| RWD03 | Cluster Forced Forward lần thứ $m\ge1$ | $R_C^{fwd}=-\beta(b^{m-1}-1)$ khi cluster hiện tại không có node eligible. **Chủ ý:** Forced Forward đầu tiên ($m=1$) có phạt bằng 0, vì cluster không có lựa chọn nào khác |
| RWD04 | Cluster Proactive Forward lần thứ $m\ge1$ | $R_C^{fwd}=-\beta b^{m-1}$ khi cluster hiện tại **có** node eligible |
| RWD05 | Requeue safety | $-\rho P_{requeue}$ (Cluster), $-\rho_M P_{requeue}$ (Management), chỉ khi RL attempt thất bại dù globally feasible. **Dormant V1**; KHÔNG tune $\rho$, $\rho_M$ |
| RWD06 | Discount | Trong một job/Forward: $\gamma_{job}=1$. Từ job này sang lần quyết định kế tiếp: $0<\gamma_g<1$ |

## 4. Kiến trúc hệ thống và API contract

| ID | Module | Input | Output / trách nhiệm |
|---|---|---|---|
| A01 | `EventSimulator` | arrivals, completion events | Cập nhật clock và phát event; single environment |
| A02 | `ExecutionManager` | `Allocate(job,node,t)` | Reserve CPU/RAM/GPU; tạo completion event; giải phóng đúng hạn |
| A03 | `QueueController` | waiting queue, resource state | Queue Sweep, defer, PRIORITY_LOCK, gọi Gate |
| A04 | `ManagementGate` | job + toàn bộ node resources | `global_eligible`; nếu false → **không** gọi RL, không tạo rollout transition |
| A05 | `CostFeatureCalculator` | job, resources, EMA, queue profile snapshot | eligible masks, pooled deterministic stats, cost theo node |
| A06 | `ManagementActor` | $o_M=(G_{outer}^{M,A},p_J)$ | Distribution/argmax trên **K cluster**; không mask cluster thiếu tài nguyên cục bộ |
| A07 | `ClusterActor` | $o_C=(H_i,G_{outer}^{C,A},p_J,q_J,\tilde p)$, candidate $\widehat{\Delta F}_{i,n}$ | Allocate vào node eligible cục bộ hoặc Forward tới cluster remote eligible và chưa visited |
| A08 | `ManagementCritic` | $z_{global}^{M,V},p_J,\tilde p$ | $V_M$; encoder riêng |
| A09 | `ClusterCritic` | $z_{global}^{C,V},c_i,p_J,q_J,v_i^{visited},\tilde p$ | $V_C$; $c_i=g_i^{(E_C^V)}$ gồm $n_i^{eligible},\bar C_i^*,v_i^{eligible}$ |
| A10 | `TrainingEngine` | hai rollout buffer | n-step A2C sau mỗi batch macro-step đầy đủ; policy bị đóng băng trong lúc thu thập |
| A11 | `EvaluationModule` | policy đã train / 4 baseline + cùng workload | Metric độc lập, đặc biệt $p_{eval}$ dùng chung |
| A12 | `ExperimentLogger` | trajectories, costs, masks, returns | Diagnostics và báo cáo |

### 4.1 Network ownership và observations

| ID | Quy tắc | Đặc tả |
|---|---|---|
| NN01 | Bốn encoder độc lập | $E_M^A,E_M^V,E_C^A,E_C^V$; KHÔNG chia sẻ learned weights giữa Actor/Critic hay giữa Management/Cluster |
| NN02 | Shared Cluster policy | Mọi cluster dùng **chung một Cluster Actor** và **chung một Cluster Critic**; không có K bộ weights riêng |
| NN03 | Node embedding | $e_{i,n}^{(E)}=E(x_{i,n})$ với raw resource features (GPU/CPU/RAM free và usage) |
| NN04 | Cluster summary | $g_i^{(E)}=[\mathrm{MEAN}_n e_{i,n}^{(E)}\Vert\mathrm{MAX}_n e_{i,n}^{(E)}\Vert h_i\Vert u_i\Vert F_i\Vert n_i^{eligible}\Vert\bar C_i^*\Vert v_i^{eligible}]$ |
| NN05 | Histogram | Với node 4 GPU, $h_i=(h_0,h_1,h_2,h_3,h_4)$ đếm số node có 0..4 GPU trống |
| NN06 | Cluster candidate score | Node score $\ell_{i,n}^{alloc}=f_{node}(e_{i,n},p_J,ctx_C,\widehat{\Delta F}_{i,n})$; Forward score có context và cờ visited của candidate |
| NN07 | Permutation invariance | Node shared MLP + cluster MEAN/MAX; pooling toàn cluster; không dùng GNN |
| NN08 | Actor vs Critic scope | Actor nhận observation cục bộ/tóm tắt theo NN04 và A06–A07; Critic nhận pooled global CTDE state; encoder và gradient độc lập |
| NN09 | `visited` vs `eligible` | $v_i^{visited}$ dùng cho Forward state; $v_i^{eligible}$ dùng cho cluster eligibility. KHÔNG dùng chung một biến $v_i$ |

### 4.2 Masks và forwarding

| ID | Action | Mask / invariant |
|---|---|---|
| MASK01 | Management cluster choice | Khi Gate cho qua, **cả K cluster đều là action khả dụng**, kể cả cluster không có node hợp lệ |
| MASK02 | Cluster Allocate | Chỉ node thuộc cluster hiện tại và đủ đồng thời GPU/CPU/RAM |
| MASK03 | Cluster Forward | Chỉ tới destination khác cluster hiện tại, chưa visited và có ít nhất một node eligible |
| MASK04 | Max Forward | $forward\_count\le K-1$ (K=3: tối đa 2 hop); reset mỗi attempt |
| MASK05 | Forced / Proactive | Không có node eligible cục bộ → chỉ được Forward; có node eligible cục bộ → được Allocate hoặc Proactive Forward |
| MASK06 | Valid-action fallback | Khi Gate globally feasible và mask đúng, luôn tồn tại đường Allocate/Forward; nếu thất bại là safety path bất thường và PHẢI log |

## 5. Queue lifecycle và scheduling state machine

| ID | Tình huống | Hành vi V1 |
|---|---|---|
| Q01 | Arrival | Enqueue; cập nhật EMA $p$ từ job **mới**; tại mỗi timestamp, gộp event rồi chạy một Queue Sweep |
| Q02 | Gate ineligible, queue size > 1 | Đưa job xuống cuối queue đúng một lần trong sweep; `defer_count += 1` |
| Q03 | Gate ineligible, queue size = 1 | Giữ chờ release; không spin, không tail-move giả |
| Q04 | `defer_count >= max_defer` | Kích hoạt `PRIORITY_LOCK` ở đầu queue; không đưa xuống tail; chặn các job phía sau đến khi job này Allocate được |
| Q05 | Locked job vẫn ineligible | Chờ resource-release event; KHÔNG bỏ qua hard constraints; không busy-wait |
| Q06 | Permanently unschedulable | Job không fit bất kỳ node nào **ngay cả khi node trống hoàn toàn** → đánh dấu terminal `UNSCHEDULABLE` rõ ràng, tránh khóa hệ thống vĩnh viễn |
| Q07 | Gate eligible | Một JobTrajectory: Management initial choice → một hoặc nhiều Cluster decision → terminal Allocate (hoặc safety Requeue) |
| Q08 | `retry_count` | Chỉ tăng khi một RL attempt thực sự thất bại; `max_retry` là safety code, không đếm Gate deferral |
| Q09 | Requeue reward | Dormant trong V1 synchronous; KHÔNG tạo training case giả để kích hoạt penalty |
| Q10 | Rollout record | Gate-only check, defer, waiting và event processing **không** sinh RL transition |

### 5.1 Controller pseudocode (chuẩn tắc ở mức hành vi)

```text
at each event timestamp t:
    process all completions(t)
    process all arrivals(t)       # EMA update only for fresh arrivals
    snapshot = queue entries present at start of this sweep
    for job in snapshot, at most once per job:
        if priority-locked job exists at head:
            if globally eligible: schedule via RL/baseline and remove on success
            else: stop sweep; wait for future release
            # no later job may overtake a still-blocked locked job
        elif cannot ever fit an empty node:
            mark UNSCHEDULABLE, remove, log
        elif globally eligible:
            one complete SchedulingAttempt; remove upon successful Allocate
        elif queue length <= 1:
            retain at head, stop sweep
        else:
            tail_requeue(job); defer_count += 1
            if defer_count reaches max_defer:
                activate PRIORITY_LOCK at head; stop sweep
    # never repeat this sweep at the same timestamp without a new event
```

**Ghi chú Priority Lock:** nếu có job đang bị lock trước khi sweep bắt đầu, job đó luôn được xét đầu tiên, kể cả khi các job khác đã nằm trong snapshot. Cấu trúc dữ liệu PHẢI bảo đảm quy tắc này.

## 6. Training, episode và bootstrap

| ID | Thành phần | Quy tắc |
|---|---|---|
| TR01 | Episode | Workload gồm N job hữu hạn, environment khởi tạo rỗng; sau khi hết arrival, drain completion/queue đến khi mọi job đã allocated-completed hoặc được ghi nhận `UNSCHEDULABLE` |
| TR02 | Macro-step | Một RL scheduling attempt thực sự cho một job: Management 1 transition; Cluster có thể >1 transition do Forward |
| TR03 | Separate buffers | `ManagementRollout` và `ClusterRollout` là hai on-policy buffer độc lập; `JobTrajectory` gắn các decision của một attempt; `SchedulingHistory` chỉ để log, không replay |
| TR04 | Batch boundary | Gom số **macro-step trọn vẹn** trước khi update (ví dụ 128 attempts); không cắt giữa một Forward trajectory |
| TR05 | Same-policy bootstrap | Khi rollout bị cắt mà chưa terminal: giữ env state, chạy các event **không tạo policy transition** tới observation kế tiếp thật sự của **đúng policy đó**; Critic tương ứng định giá. KHÔNG bịa `next_obs` |
| TR06 | Terminal bootstrap | Terminal thật của episode: $V_M=V_C=0$ |
| TR07 | Mixed discounts | $\gamma=1$ qua Cluster Forward trong một job; $\gamma_g$ giữa các scheduling attempt (không theo thời gian vật lý tính bằng giây) |
| TR08 | n-step target | $G_t^{(n)}=\sum_{k=0}^{n-1}(\prod_{j=0}^{k-1}\gamma_{t+j})r_{t+k}+(\prod_{j=0}^{n-1}\gamma_{t+j})V(s_{t+n})$ nếu chưa terminal; cắt tại done; $A_t=G_t-V(s_t)$ |
| TR09 | Loss | $\mathcal L=\mathcal L_{actor}+c_v\mathcal L_{critic}-c_e\bar H$; $\mathcal L_{actor}=-E[\log\pi(a\mid o)A]$; $\mathcal L_{critic}=E[(V-G)^2]$ |
| TR10 | Optimizers | Adam; optimizer Actor và Critic riêng; có gradient clipping; gradient actor/critic chỉ cập nhật encoder sở hữu tương ứng |
| TR11 | On-policy update | Giữ cả hai policy cố định trong lúc thu thập batch; sau batch, cập nhật cả hai từ buffer riêng rồi xóa buffer |
| TR12 | Training action | Sample từ masked categorical policy; entropy chỉ tính trên action valid |
| TR13 | Validation/Test action | Deterministic argmax trên action valid; đóng băng weights, nhưng EMA profile theo arrivals vẫn cập nhật |
| TR14 | Checkpoint | `latest` và `best` lưu đầy đủ weights Management + Shared Cluster cùng training step. `best` được chọn theo validation fragmentation + feasibility checks, **không** theo test |

### 6.1 Transition schema

| Key | Management transition | Cluster transition |
|---|---|---|
| `policy_id` | `management` | `cluster_shared` |
| `episode_id, attempt_id, job_id` | Bắt buộc | Bắt buộc |
| `actor_observation` | $o_M$ | $o_C$ |
| `critic_state` | $s_M^V$ | $s_C^V$ |
| `action_mask, action` | Chọn trong K cluster | Allocate node / Forward destination |
| `log_prob, value_pred` | $\log\pi_M,V_M$ | $\log\pi_C,V_C$ |
| `reward` | Management reward cuối | Allocate reward hoặc Forward reward |
| `discount_to_next` | $\gamma_g$ (hoặc terminal) | `1` nếu bước kế là cùng job, $\gamma_g$ nếu sang job kế |
| `terminal, truncated` | Tách episode vs rollout | Tách episode vs rollout |
| `next_policy_critic_state` | Decision Management thật kế tiếp | Decision Cluster thật kế tiếp (có thể ở cluster khác) |

**Ghi chú hiện thực:** `next_policy_critic_state` chỉ xác định khi xuất hiện một observation hợp lệ. Khi lookahead PHẢI giữ tính on-policy và trạng thái môi trường: không cập nhật weights, không nuốt mất decision kế tiếp. N-step horizon đề xuất đo bằng macro-step và đi qua mọi micro-Forward của các macro-step đó.

## 7. Evaluation protocol

| ID | Metric / quy tắc | Định nghĩa / kỳ vọng |
|---|---|---|
| EV01 | Benchmark schedulers | MARL so với đúng 4 baseline: Random Valid, First Fit, Best Fit (least remaining GPU), RR cluster + Best Fit |
| EV02 | Frozen policies | Không update mạng khi validation/test; arrival EMA vẫn chạy online vì là input V1 |
| EV03 | Common fragmentation evaluator | $p_{eval}(t)$ tính từ **cùng chuỗi arrival bên ngoài**; không dùng queue riêng của model; không đưa ngược vào policy/reward; dùng chung để đo $\bar F_{eval}$ trung bình theo thời gian |
| EV04 | Structural fragmentation | $B_4(t)=\frac{\sum_n r_n\mathbf1(0<r_n<4)}{\sum_n r_n+\varepsilon}$ (tỷ lệ GPU trống nằm ở node chỉ trống một phần; thấp hơn là ít phân mảnh hơn); báo trung bình theo thời gian, độc lập với workload profile |
| EV05 | Load imbalance | Trung bình theo thời gian của $L(s)$; GPU utilization theo cluster và toàn cục |
| EV06 | Wait / throughput | Waiting time trung bình và p95, riêng nhóm job 4-GPU; makespan; số job hoàn thành |
| EV07 | Scheduler success | Allocation success, Gate deferrals, RL retries/exhausted (thường bằng 0 ở V1), số UNSCHEDULABLE |
| EV08 | Forward | Tổng và theo attempt, forced/proactive, tỷ lệ $i_{init}=i_{final}$ |
| EV09 | Cost diagnostic | $C_{init}^*$ nếu hợp lệ so với $C_{final}$ thực tế; không coi sentinel 0 là cost thật |
| EV10 | Learning diagnostic | Entropy Actor và số action valid của Management/Cluster; explained variance của Critic tương ứng (return variance bằng 0 → N/A); tỷ lệ $\widehat{\Delta L}$ bị clip |
| EV11 | Checkpoint selection | Tối ưu $\bar F_{eval}$ trên validation, kèm kiểm tra feasibility/deadlock/waiting; giữ test sạch |
| EV12 | Split / seeds | Train/validation/test tách biệt; Philly ưu tiên chia theo thời gian (70/15/15 chỉ là gợi ý); dùng nhiều workload seed và random seed |

**Cảnh báo công bằng:** KHÔNG chỉnh arrival riêng cho từng scheduler để chúng đạt cùng GPU utilization. Chênh lệch utilization là một phần của kết quả.

## 8. Hyperparameters và configuration (chưa khóa giá trị)

Cột "Loại" cho biết tham số là cấu hình môi trường (E), reward/cost (R), huấn luyện (T) hay đánh giá (V). Giá trị thực tế dùng trong thí nghiệm nằm ở `configs/*.json`.

| Loại | Parameter | Giá trị thử nghiệm | Ghi chú |
|---|---|---|---|
| E | `cluster_count, nodes_per_cluster, gpus_per_node` | `3, 4, 4` | V1 đồng nhất; 48 GPU |
| E | `cpu_capacity, ram_capacity` | `16, 64 GB` | Giá trị xuất phát; KHÔNG bắt buộc phải là ràng buộc non-binding |
| E | `episode_jobs_N` | TBD (gợi ý 500) | Arrival hữu hạn; drain đến terminal |
| E | `max_defer, max_retry` | TBD | `max_defer` kích hoạt PRIORITY_LOCK; `max_retry` là safety |
| R | `alpha_ema, lambda_queue` | TBD | $\lambda_Q$ khác $\lambda_M$ (phạt Management) |
| R | `w` | `0.2` | Ưu tiên fragmentation |
| R | `epsilon_F, epsilon_L` | Dương, TBD | Ổn định số học |
| R | `lambda_M, beta, b` | TBD, TBD, `b>1` | Phạt Forward; `beta>0` |
| R | `L_scale` | Random Valid training p95 | Tính khi chạy calibration, lưu cố định |
| T | `gamma_global` | `(0,1)`, TBD | Discount giữa các macro-step |
| T | `rollout_macro_batch` | `128` | Đề xuất |
| T | `n_step_horizon` | `16` macro-step | Đề xuất; triển khai mixed discount |
| T | `actor_lr / critic_lr` | `3e-4 / 1e-3` | Adam, hai mạng riêng |
| T | `value_coef / entropy_coef` | `0.5 / 0.01` | Không khóa |
| T | `gradient_clip_norm` | `0.5` | Giá trị thử nghiệm |
| V | `load_levels` | `40%, 65%, 85%` offered | Có thể đổi khi đo workload |
| V | `synthetic_duration` | Hằng số `x` giây | Chỉ cho synthetic/debug; Philly giữ runtime gốc |
| V | `trace_time_scale` | `s=1` mặc định | Nếu khác 1 phải báo |

## 9. Acceptance criteria và tests

| ID | Test | Điều kiện pass |
|---|---|---|
| TST01 | Resource conservation | Tổng free + allocated đúng bằng capacity ở mỗi node; không âm; không oversubscription |
| TST02 | One job one node | Không bao giờ split một job giữa nhiều node/cluster |
| TST03 | Gate | Global ineligible: 0 actor call, 0 rollout transition, đúng Queue lifecycle |
| TST04 | Management mask | Khi có global eligible: cả K lựa chọn cluster ban đầu vẫn có thể được sample/argmax |
| TST05 | Cluster mask | Allocate luôn hợp lệ CPU/RAM/GPU; Forward chỉ tới cluster khác, unvisited, eligible |
| TST06 | Forward bound | Không quá K−1 Forward; visited được reset mỗi attempt |
| TST07 | Cost | Snapshot trước/sau dùng cùng $\tilde p$; $\Delta F$ đúng công thức ở cả dấu âm và dương; không có NaN/inf |
| TST08 | Sentinel | Cluster rỗng: $\bar C_i^*=0$, $v_i^{eligible}=0$; không nhầm với cost 0 thật |
| TST09 | Queue sweep | Mỗi job được xét tối đa một lần/sweep; tail requeue đúng một lần; không lặp trong cùng timestamp |
| TST10 | Priority lock | Locked head không bị tail requeue, không bị vượt; chỉ unlock sau allocation hoặc terminal impossible tường minh |
| TST11 | Impossibility guard | Job không fit node trống được xử lý `UNSCHEDULABLE`; không deadlock vô hạn |
| TST12 | Completion | Release chính xác tại thời điểm allocate + duration; nhiều job chạy đồng thời release đúng |
| TST13 | Rollout isolation | Management 1 transition/attempt; Cluster ≥1; Gate-only 0; không dùng experience replay |
| TST14 | Bootstrap | Terminal bằng 0; truncated dùng next valid state cùng policy, bỏ qua event-only action; mixed discount đúng |
| TST15 | Network sharing | Shared Cluster weights dùng chung mọi cluster; bốn encoder và gradient độc lập |
| TST16 | Eval fairness | Workload, initial resources, queue policy giống hệt giữa MARL và 4 baseline |
| TST17 | Metrics isolation | $p_{eval}$ chỉ dùng external arrivals, không phản hồi vào scheduler |
| TST18 | Trace preprocessing | Giữ {1,2,4}, timestamp hợp lệ và single-node; giữ runtime; hạch toán các record bị lọc |
| TST19 | Requeue safety | Các đường lỗi RL dormant không bị kích hoạt giả trong môi trường synchronous eligible |
| TST20 | Checkpoints | Save/restore đầy đủ model Management + Cluster; deterministic eval cùng seed cho kết quả giống nhau |

## 10. Trình tự hiện thực

| Phase | Deliverable | Bắt buộc pass |
|---|---|---|
| P0 — Schema & configs | Job/Node/Cluster, event types, config, invariant validators | TST01–02 |
| P1 — Discrete-event simulator | arrivals, execution/completion, queue sweep, Gate, PRIORITY_LOCK | TST03, TST09–12 |
| P2 — Cost & features | EMA, queue profile, F/ΔF, L/ΔL, `CostFeatureCalculator`, masks | TST04–08 |
| P3 — Baselines | Bốn baseline dùng chung simulator/controller | TST16 |
| P4 — MARL networks | 4 encoder, Management Actor/Critic, Shared Cluster Actor/Critic | TST15 |
| P5 — Training engine | JobTrajectory, hai buffer, n-step, bootstrap, A2C, checkpoint | TST13–14, TST20 |
| P6 — Workload & evaluation | Synthetic + Philly đã lọc, calibration, metric/log công bằng | TST16–19 |
| P7 — Experiment/report | Multi-seed, các load level, validation/test, plots và findings | Toàn bộ test + config tái lập được |

## 11. V2+ backlog và rủi ro hoãn

| Code | Trạng thái | Vấn đề / hướng nghiên cứu sau V1 |
|---|---|---|
| R1 | DEFER | Reward fragmentation không phạt trực tiếp thời gian chờ ở Gate của job GPU lớn; xem xét reward thay thế/ablation |
| R2 | DEFER | Proactive Forward có thể về gần 0 do penalty và do Manager biết cluster best-cost; xem xét ablation No-Forward |
| R3 | DEFER | Management reward nhiễu vì phụ thuộc node do Cluster Agent chọn; xem xét reward shaping theo cluster |
| R4 | DEFER | $\gamma_g$ theo macro-step không phải thời gian thực; xem xét discount thời gian liên tục |
| R5 | DEFER | Single environment làm phương sai gradient cao; xem xét parallel env / structured sampling |
| V2-A | DEFER | Cluster không đồng nhất, capacity > 4, số node thay đổi, histogram thích ứng |
| V2-B | DEFER | Fragmentation đa tài nguyên và tối ưu stranded GPU: GPU/CPU/RAM |
| V2-C | DEFER | Feature remaining-time, critic nhận biết queue, multi-queue/workload scheduling phức tạp |
| V2-D | DEFER | PPO, reward normalization nâng cao, huấn luyện Requeue penalty, ablation Greedy-C / No-Forward |

## 12. Non-goals và tham số chưa khóa

**Không thuộc V1:** GNN, PPO, parallel environment, reward fragmentation đa tài nguyên, baseline Greedy-C, ablation No-Forward, thêm feature remaining-time vào policy, giả lập độ trễ mạng khi Forward, cố ý sinh lỗi RL để tune requeue penalty.

**Chưa khóa:** $\alpha$, $\lambda_Q$, $\lambda_M$, $\beta$, $b$, $\gamma_g$, `max_defer`, `max_retry`, $N$, learning rates, batch size, horizon, clip norm, trace time-scaling và bộ sinh CPU/RAM demand. Đây là config/tuning, không phải quyết định kiến trúc mới.

**Giới hạn mô hình:** node 4 GPU đồng nhất, GPU độc quyền, cấp phát đồng bộ và deterministic, workload đã lọc. Mô hình không khẳng định đại diện cho toàn bộ hệ Kubernetes hay datacenter thực tế.

**Rủi ro nghiên cứu R1–R5:** ghi nhận để thảo luận ở V2+; KHÔNG áp dụng lặng lẽ vào V1.

## Phụ lục A: ánh xạ module sang repo và metric

### A.1 Module sang thư mục

| Thành phần spec | Thư mục trong `src/gpusched/` |
|---|---|
| Schema, config, validator, công thức dùng chung (P0, P2) | `contracts/` |
| Simulator, queue, cost, observation (P1, P2) | `sim/` |
| 4 baseline (P3) | `baselines/` |
| Calibration $L_{scale}$ (F10) | `calibration/` |
| Network, rollout, trainer, checkpoint (P4, P5) | `learning/` |
| Synthetic + Philly workload (P6) | `workload/` |
| Metric, evaluator, diagnostics (EV01–EV12) | `eval/` |
| Ghép hai phía, chạy thí nghiệm (P7) | `experiments/` |

### A.2 Metric trong spec sang cột trong `combined_metrics.csv`

| Metric spec | Cột CSV | Chiều tốt hơn |
|---|---|---|
| $\bar F_{eval}$ (EV03) | `f_eval` | Thấp hơn |
| $B_4$ (EV04) | `b4` | Thấp hơn |
| Load imbalance (EV05) | `load_imbalance`, `gpu_utilization_*` | Thấp hơn (utilization: không có chiều tốt/xấu cố định) |
| Waiting (EV06) | `waiting_mean`, `waiting_p95`, `waiting_gpu4_*` | Thấp hơn |
| Makespan, completion, unschedulable (EV06–EV07) | `makespan`, `completed`, `unschedulable` | — |
| Gate deferral (EV07) | `defer_count` | — |
| Forward (EV08) | `forward_total`, `forward_forced`, `forward_proactive`, `forward_per_attempt`, `initial_equals_final_rate` | — |
| Allocation success (EV07) | `allocation_success_rate` | Cao hơn |

## Phụ lục B: thay đổi so với bản 09/11/2026

Không có quyết định thiết kế nào bị đổi. Các thay đổi:

1. **Tiêu đề:** thêm phiên bản tài liệu, ngày cập nhật và quy tắc nguồn chân lý (spec định hành vi, config định giá trị số).
2. **Mã tham chiếu không còn tồn tại:** dòng "K1–K10, B1–B6, N1–N5 đã thống nhất" được bỏ vì các mã này không có định nghĩa trong tài liệu. Chúng thuộc chuỗi review gốc.
3. **Sửa tham chiếu sai:** NN08 ghi "theo S4" (không tồn tại, S04 là hard constraints) → sửa thành "theo NN04 và A06–A07".
4. **Mục 0 mới:** bảng ký hiệu, nêu rõ các ký hiệu dễ nhầm ($\rho_{offered}$ vs $\rho$ ở RWD05; $\lambda_Q$ vs $\lambda_M$; $b$ vs $B_4$; attempt vs macro-step).
5. **RWD03:** ghi rõ việc Forced Forward đầu tiên có phạt 0 là **chủ ý** (công thức $b^{m-1}-1$ cho $m=1$).
6. **EV04:** thêm diễn giải bằng lời cho $B_4$ và chiều tốt hơn.
7. **Mục 8:** thêm cột "Loại" (E/R/T/V), bỏ chữ "non-binding không bắt buộc" gây khó hiểu thành "KHÔNG bắt buộc phải là ràng buộc non-binding".
8. **Phụ lục A mới:** ánh xạ module sang thư mục repo và metric spec sang cột CSV.
9. **Từ khóa chuẩn:** PHẢI / KHÔNG ĐƯỢC / NÊN dùng nhất quán ở các điều khoản bắt buộc.
