"""C0 - Toan bo tham so chung (I3 Configuration, D1-D6).

Quy uoc trang thai (theo spec):  FIXED = da chot | TUNE = gia tri thu nghiem, co the doi.
Moi config la frozen dataclass; doi gia tri bang cach tao file JSON trong configs/ (khong sua code).

TODO(chung, WP0): ca hai doc lai tung gia tri TUNE va xac nhan gia tri khoi dau.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Tuple, Type, TypeVar

T = TypeVar("T")


def _build(cls: Type[T], data: Dict[str, Any]) -> T:
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"{cls.__name__}: truong khong biet {sorted(unknown)}")
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items()})  # type: ignore[call-arg]


@dataclass(frozen=True)
class EnvironmentConfig:
    num_clusters: int = 3            # FIXED V1 (K)
    nodes_per_cluster: int = 4       # FIXED V1 (M)
    gpu_per_node: int = 4            # FIXED V1
    cpu_per_node: int = 16           # TUNE (cores)
    ram_gib_per_node: int = 64       # TUNE (GiB)
    max_defer: int = 5               # D5: dat nguong thi kich hoat PRIORITY_LOCK
    max_retry: int = 3               # TUNE: an toan cho RL attempt that bai (dormant o V1)
    episode_jobs_n: int = 500        # D5

    @property
    def total_gpus(self) -> int:
        return self.num_clusters * self.nodes_per_cluster * self.gpu_per_node

    @property
    def cluster_gpus(self) -> int:
        return self.nodes_per_cluster * self.gpu_per_node

    @property
    def forward_count_max(self) -> int:
        """MASK04: toi da K-1 lan Forward moi attempt."""
        return self.num_clusters - 1

    def validate(self) -> None:
        for name in ("num_clusters", "nodes_per_cluster", "gpu_per_node", "cpu_per_node",
                     "ram_gib_per_node", "max_defer", "max_retry", "episode_jobs_n"):
            if getattr(self, name) <= 0:
                raise ValueError(f"EnvironmentConfig.{name} phai > 0")
        if self.num_clusters < 2:
            raise ValueError("Can it nhat 2 cluster de Forward co y nghia")


@dataclass(frozen=True)
class FragmentationConfig:
    gpu_demands: Tuple[int, ...] = (1, 2, 4)                 # FIXED: D = {1,2,4}
    p_init: Tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)        # D5: khoi tao EMA deu
    alpha_ema: float = 0.05                                  # D5
    lambda_queue: float = 1.0                                # D5 (khac lambda_M cua reward!)
    w: float = 0.2                                           # TUNE: trong so load balancing
    epsilon_f: float = 1e-8
    epsilon_l: float = 1e-8
    l_scale: float = 1.0                                     # D1: placeholder; calibration (A6) ghi de
    l_scale_origin: str = "placeholder_unit_test"            # A6 ghi "calibrated_random_valid" khi calibrate

    L_SCALE_ORIGINS = ("placeholder_unit_test", "calibrated_random_valid")

    def require_calibrated(self) -> None:
        """Goi truoc training/eval THAT (D1, F10). l_scale=1.0 placeholder chi dung cho unit test."""
        if self.l_scale_origin != "calibrated_random_valid":
            raise RuntimeError("l_scale chua calibrate bang Random Valid tren training workload (A6) - "
                               "khong duoc train/eval that voi placeholder")

    def validate(self) -> None:
        if len(self.p_init) != len(self.gpu_demands):
            raise ValueError("p_init va gpu_demands phai cung do dai")
        if abs(sum(self.p_init) - 1.0) > 1e-9:
            raise ValueError("p_init phai co tong = 1")
        if not (0.0 < self.alpha_ema <= 1.0):
            raise ValueError("alpha_ema trong (0,1]")
        if self.lambda_queue < 0:
            raise ValueError("lambda_queue >= 0")
        if not (0.0 <= self.w <= 1.0):
            raise ValueError("w trong [0,1]")
        if self.l_scale <= 0 or self.epsilon_f <= 0 or self.epsilon_l <= 0:
            raise ValueError("l_scale, epsilon_* phai > 0")
        if self.l_scale_origin not in self.L_SCALE_ORIGINS:
            raise ValueError(f"l_scale_origin phai thuoc {self.L_SCALE_ORIGINS}")


@dataclass(frozen=True)
class WorkloadConfig:
    gpu_demands: Tuple[int, ...] = (1, 2, 4)
    gpu_demand_probs: Tuple[float, ...] = (1 / 3, 1 / 3, 1 / 3)   # TUNE (synthetic)
    synthetic_duration_seconds: float = 3.0                      # D6 (hang so, khong phu thuoc GPU)
    philly_use_trace_duration: bool = True                       # D6: Philly giu runtime that
    cpu_choices: Tuple[int, ...] = (1, 2, 4, 8)                  # D3: uniform roi rac, doc lap
    ram_gib_choices: Tuple[int, ...] = (4, 8, 16, 32)            # D3
    offered_load_levels: Tuple[float, ...] = (0.40, 0.65, 0.85)  # W06
    default_offered_load: float = 0.65
    trace_time_scale: float = 1.0                                # W05: s; s != 1 phai bao cao

    def expected_gpu_seconds_per_job(self) -> float:
        """E[G*T] cho synthetic (T hang so)."""
        return sum(p * d for p, d in zip(self.gpu_demand_probs, self.gpu_demands)) \
            * self.synthetic_duration_seconds

    def arrival_rate(self, offered_load: float, total_gpus: int) -> float:
        """W06: lambda_a = rho * G_total / E[G*T] (job/giay). Voi trace: do E[G*T] thuc te thay vi ham nay."""
        return offered_load * total_gpus / self.expected_gpu_seconds_per_job()

    def validate(self) -> None:
        if len(self.gpu_demand_probs) != len(self.gpu_demands):
            raise ValueError("gpu_demand_probs va gpu_demands phai cung do dai")
        if abs(sum(self.gpu_demand_probs) - 1.0) > 1e-9:
            raise ValueError("gpu_demand_probs phai co tong = 1")
        if self.synthetic_duration_seconds <= 0 or self.trace_time_scale <= 0:
            raise ValueError("duration va trace_time_scale phai > 0")
        if not all(0 < x <= 1.5 for x in self.offered_load_levels):
            raise ValueError("offered_load_levels bat thuong")


@dataclass(frozen=True)
class RewardConfig:
    """RWD01-RWD06. Cac gia tri duoi day la TUNE (spec: TBD)."""
    lambda_m: float = 0.5        # Initial Penalty cua Management
    beta: float = 0.05           # Forward penalty co so (beta > 0)
    b: float = 2.0               # he so mu (b > 1)
    gamma_job: float = 1.0       # FIXED: khong chiet khau trong cung mot job/Forward
    gamma_global: float = 0.97   # TUNE: giua cac macro-step
    rho: float = 0.5             # Requeue penalty Cluster (DORMANT V1, khong tune)
    rho_m: float = 0.5           # Requeue penalty Management (DORMANT V1, khong tune)
    values_signed_off: bool = False  # True CHI khi ca nhom da ky lambda_m/beta/b/gamma_global (spec muc 8: TBD)

    def require_signed_off(self) -> None:
        """Goi truoc training that. Gia tri mac dinh la TUNE de chay thu, chua phai quyet dinh nghien cuu."""
        if not self.values_signed_off:
            raise RuntimeError("RewardConfig chua duoc ky (lambda_m, beta, b, gamma_global): dat "
                               "values_signed_off=true trong configs/*.json sau khi ca nhom thong nhat")

    def validate(self) -> None:
        if self.beta <= 0 or self.b <= 1:
            raise ValueError("beta > 0 va b > 1")
        if self.gamma_job != 1.0:
            raise ValueError("gamma_job FIXED = 1.0 trong V1")
        if not (0.0 < self.gamma_global < 1.0):
            raise ValueError("gamma_global trong (0,1)")
        if self.lambda_m < 0 or self.rho < 0 or self.rho_m < 0:
            raise ValueError("lambda_m, rho, rho_m >= 0")


@dataclass(frozen=True)
class TrainingConfig:
    rollout_macro_batch: int = 128    # TR04
    n_step_horizon: int = 16          # TR08 (do bang macro-step)
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    grad_clip_norm: float = 0.5
    node_embed_dim: int = 32          # TUNE
    hidden_dim: int = 64              # TUNE
    num_episodes: int = 300           # TUNE
    checkpoint_dir: str = "checkpoints"
    device: str = "cpu"
    shadow_action_mode: str = "sample"  # Quyet dinh 2: shadow lookahead chon action bang policy k ("sample"|"argmax")

    def validate(self) -> None:
        for name in ("rollout_macro_batch", "n_step_horizon", "node_embed_dim", "hidden_dim",
                     "num_episodes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"TrainingConfig.{name} phai > 0")
        if self.grad_clip_norm <= 0 or self.actor_lr <= 0 or self.critic_lr <= 0:
            raise ValueError("lr va grad_clip_norm phai > 0")
        if self.shadow_action_mode not in ("sample", "argmax"):
            raise ValueError("shadow_action_mode phai la 'sample' hoac 'argmax'")


@dataclass(frozen=True)
class EvaluationConfig:
    num_eval_seeds: int = 5                              # EV12: muc tieu 5-10
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)   # train/val/test (goi y)
    deterministic_policy: bool = True                    # TR13: argmax tren hanh dong hop le
    epsilon_b: float = 1e-8                              # B4
    results_dir: str = "results"

    def validate(self) -> None:
        if abs(sum(self.split_ratios) - 1.0) > 1e-9:
            raise ValueError("split_ratios phai co tong = 1")
        if self.num_eval_seeds <= 0:
            raise ValueError("num_eval_seeds > 0")


@dataclass(frozen=True)
class SeedConfig:
    """I4: bon nguon ngau nhien tach rieng. CPU/RAM generator va synthetic_fill suy ra tu
    workload_seed qua contracts.seeds.derive_seed(workload_seed, label)."""
    workload_seed: int = 0
    network_seed: int = 1
    policy_seed: int = 2
    baseline_seed: int = 3


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "v1_default"
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    frag: FragmentationConfig = field(default_factory=FragmentationConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for c in (self.env, self.frag, self.workload, self.reward, self.training, self.evaluation):
            c.validate()
        if self.frag.gpu_demands != self.workload.gpu_demands:
            raise ValueError("frag.gpu_demands phai trung workload.gpu_demands")
        if max(self.frag.gpu_demands) > self.env.gpu_per_node:
            raise ValueError("GPU demand lon hon dung luong node")
        if max(self.workload.cpu_choices) > self.env.cpu_per_node:
            raise ValueError("cpu_choices vuot cpu_per_node -> job co the UNSCHEDULABLE")
        if max(self.workload.ram_gib_choices) > self.env.ram_gib_per_node:
            raise ValueError("ram_gib_choices vuot ram_gib_per_node -> job co the UNSCHEDULABLE")

    def require_ready_for_training(self) -> None:
        """Chan train/eval that bang gia tri placeholder (cam nang A6/B3d). Unit test KHONG goi ham nay."""
        self.frag.require_calibrated()
        self.reward.require_signed_off()

    # ---- (de)serialization ----
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            name=d.get("name", "v1_default"),
            env=_build(EnvironmentConfig, d.get("env", {})),
            frag=_build(FragmentationConfig, d.get("frag", {})),
            workload=_build(WorkloadConfig, d.get("workload", {})),
            reward=_build(RewardConfig, d.get("reward", {})),
            training=_build(TrainingConfig, d.get("training", {})),
            evaluation=_build(EvaluationConfig, d.get("evaluation", {})),
            seeds=_build(SeedConfig, d.get("seeds", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def config_hash(self) -> str:
        """Dung de luu snapshot trong moi experiment (I4)."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
