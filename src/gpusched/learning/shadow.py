"""Cum 5 - T5.2 | Shadow Simulator Clone Bootstrap (Quyet dinh 2) | Cam nang: phieu B3c | Spec: TR05, TR06 | Test: TST14, QD2

Tai ranh gioi batch (policy version k, da xong tron cac attempt):
  1. shadow = sim.clone(); luu/clone RNG sampling cua Learning (khong lam tien RNG that).
  2. Shadow chay toi MANAGEMENT ke tiep => V_M (critic k); terminal truoc => 0.
  3. Ap action policy k (TrainingConfig.shadow_action_mode) CHI tren shadow => CLUSTER dau tien => V_C; terminal => 0.
  4. Huy shadow; khong sinh transition; khong ghi log. Sau do moi update -> k+1.
TODO(C5):
  [ ] bootstrap_values(...) theo 4 buoc tren.
  [ ] Test: state_fingerprint sim that va trang thai RNG truoc/sau byte-equal; terminal -> 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..contracts.decision import SchedulingAction, Terminal
from ..contracts.enums import DecisionType, PlacementStatus
from .masking import masked_distribution, select_action_index


@dataclass(frozen=True)
class BootstrapValues:
    management: Optional[float]
    cluster: Optional[float]


def bootstrap_values(sim, policies, cfg, rng) -> BootstrapValues:
    import torch

    shadow = sim.clone()
    management_obs = shadow.run_until_next_decision()

    if isinstance(management_obs, Terminal):
        return BootstrapValues(management = 0.0, cluster=0.0)
    if management_obs.decision_type != DecisionType.MANAGEMENT:
        raise  RuntimeError("Shadow bootstrap have to start at Management")

    def tensor(values):
        return torch.as_tensor(
            values, dtype = torch.float32, device = cfg.training.device,
        )

    with torch.no_grad():
        management_features = (
            tensor(management_obs.node_features),
            tensor(management_obs.cluster_stats),
            tensor(management_obs.job_features),
        )
        value_m = policies["management_critic"](
            *management_features, tensor(management_obs.p_tilde),
        ).item()

        logits = policies["management_actor"](*management_features)
        distribution = masked_distribution(logits, management_obs.management_mask)

        deterministic = cfg.training.shadow_action_mode == "argmax"
        shadow_rng = None
        if not deterministic:
            shadow_rng = torch.Generator(device=rng.device)
            shadow_rng.set_state(rng.get_state())

        cluster_index = select_action_index(distribution, deterministic=deterministic, generator=shadow_rng).item()

        result = shadow.apply_action(SchedulingAction.select_cluster(cluster_index))
        if result.status != PlacementStatus.OK:
            raise RuntimeError(f"Shadow select Cluster fail: {result.error}")

        cluster_obs = shadow.run_until_next_decision()
        if isinstance(cluster_obs, Terminal):
            return BootstrapValues(management=value_m, cluster=0.0)
        if cluster_obs.decision_type != DecisionType.CLUSTER:
            raise RuntimeError("Shadow must choose cluster after SELECT CLUSTER")

        value_c = policies["cluster_critic"](
            tensor(cluster_obs.node_features),
            tensor(cluster_obs.cluster_stats),
            tensor(cluster_obs.job_features),
            tensor(cluster_obs.p_tilde),
            current_cluster=cluster_obs.current_cluster,
            q_j=cluster_obs.q_j,
            visited_flags=tensor(cluster_obs.visited_flags),
        ).item()

        return BootstrapValues(management=value_m, cluster=value_c)
