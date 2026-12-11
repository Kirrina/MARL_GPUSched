"""Cum 5 - T5.3 | A2C trainer hai policy | Cam nang: phieu B3d | Spec: TR01-TR13 | Test: TST13 (that), IC2

TODO(C5):
  [ ] __init__: cfg.require_ready_for_training() (l_scale da calibrate + RewardConfig da ky); 4 mang + optimizer
      Actor/Critic rieng (TR10); RNG policy rieng; 2 buffer.
  [ ] collect_batch(sim): vong C2 (run_until_next_decision / apply_action), reward tu learning/rewards.py,
      dong JobTrajectory sau ALLOCATE; batch = N attempt hoan chinh; Terminal som => batch ngan hop le.
  [ ] train_one_update(sim): collect -> (terminal ? 0 : shadow.bootstrap_values) -> n-step/advantage rieng M va C
      -> loss actor + c_v*critic - c_e*entropy -> clip grad -> update DONG BO ca hai (TR11) -> diagnostics dict.
  [ ] V1: MOT environment (S10). Parallel env / tron episode la R5 - DEFER V2+, khong ap dung ngam.
"""
from __future__ import annotations

from typing import Dict, Optional

from ..contracts.config import ExperimentConfig
from ..contracts import formulas
from ..contracts.decision import DecisionPoint, Terminal, SchedulingAction, cluster_stats_names
from ..contracts.enums import DecisionType, ActionType, PolicyId, PlacementStatus
from ..contracts.runner import InvalidActionError
from ..eval.diagnostics import training_diagnostics
from .networks import build_networks
from .rewards import cluster_forward_reward
from .rollout import ManagementRollout, ClusterRollout, JobTrajectory,n_step_targets ,append_completed_trajectory, close_job_trajectory, Transition
from .masking import masked_distribution, select_action_index
from . import shadow

class A2CTrainer:
    def __init__(self, cfg: ExperimentConfig):
        import torch

        cfg.require_ready_for_training()
        self.cfg = cfg
        self.active_trajectories = {}
        self.batch_clipped_delta_l_flags = []
        self.batch_allocation_costs = []

        self.policies = build_networks(
            cfg.env,
            cfg.training,
            cfg.seeds.network_seed,
        )

        self.management_actor_optimizer = torch.optim.Adam(
            self.policies["management_actor"].parameters(),
            lr = cfg.training.actor_lr,
        )
        self.management_critic_optimizer = torch.optim.Adam(
            self.policies["management_critic"].parameters(),
            lr=cfg.training.critic_lr,
        )
        self.cluster_actor_optimizer = torch.optim.Adam(
            self.policies["cluster_actor"].parameters(),
            lr=cfg.training.actor_lr,
        )
        self.cluster_critic_optimizer = torch.optim.Adam(
            self.policies["cluster_critic"].parameters(),
            lr=cfg.training.critic_lr,
        )

        self.management_rng = torch.Generator(
            device=cfg.training.device,
        ).manual_seed(cfg.seeds.policy_seed)

        self.cluster_rng = torch.Generator(
            device=cfg.training.device,
        ).manual_seed(cfg.seeds.policy_seed + 1)

        self.management_buffer = ManagementRollout()
        self.cluster_buffer = ClusterRollout()

        self.policy_version = 0

    def collect_batch(self, sim) -> int:
        import torch
        self.management_buffer.clear()
        self.cluster_buffer.clear()
        self.active_trajectories.clear()
        self.batch_clipped_delta_l_flags.clear()
        self.batch_allocation_costs.clear()

        completed_attempts = 0
        target_attempts = self.cfg.training.rollout_macro_batch
        self.last_batch_terminal = False

        while completed_attempts < target_attempts:
            decision = sim.run_until_next_decision()

            if isinstance(decision, Terminal):
                self.last_batch_terminal = True
                if self.management_buffer.transitions:
                    self.management_buffer.transitions[-1].terminal = True
                if self.cluster_buffer.transitions:
                    self.cluster_buffer.transitions[-1].terminal = True
                break

            if not isinstance(decision, DecisionPoint):
                raise TypeError(f"Simulator don't support that {type(decision)}")

            key = (decision.episode_id, decision.attempt_id)
            device = self.cfg.training.device

            node_features = torch.as_tensor(
                decision.node_features, dtype=torch.float32, device=device,
            )
            cluster_stats = torch.as_tensor(
                decision.cluster_stats, dtype=torch.float32, device=device,
            )
            job_features = torch.as_tensor(
                decision.job_features, dtype=torch.float32, device=device,
            )
            p_tilde = torch.as_tensor(
                decision.p_tilde, dtype=torch.float32, device=device,
            )

            with torch.no_grad():
                if decision.decision_type == DecisionType.MANAGEMENT:
                    if key in self.active_trajectories:
                        raise RuntimeError(f"Attempt {key} had Management transition")

                    if decision.management_mask is None:
                        raise RuntimeError("Management decision lacks of management_mask")

                    logits = self.policies["management_actor"](
                        node_features, cluster_stats, job_features,
                    )
                    value = self.policies["management_critic"](
                        node_features, cluster_stats, job_features, p_tilde,
                    )

                    action_mask = list(decision.management_mask)
                    distribution = masked_distribution(logits, action_mask)
                    action_index = select_action_index(
                        distribution=distribution,
                        deterministic=False,
                        generator=self.management_rng,
                    )
                    action_number = int(action_index.item())
                    log_prob = float(distribution.log_prob(action_index).item())
                    value_pred = float(value.item())
                    action = SchedulingAction.select_cluster(action_number)
                    policy_id = PolicyId.MANAGEMENT

                    trajectory = JobTrajectory(
                        episode_id=decision.episode_id,
                        attempt_id=decision.attempt_id,
                        job_id=decision.job_id,
                    )
                    trajectory.management = Transition(
                        policy_id=policy_id,
                        episode_id=decision.episode_id,
                        attempt_id=decision.attempt_id,
                        job_id=decision.job_id,
                        actor_observation=decision,
                        critic_state=decision,
                        action_mask=action_mask,
                        action=action_number,
                        log_prob=log_prob,
                        value_pred=value_pred,
                    )
                    self.active_trajectories[key] = trajectory
                elif decision.decision_type == DecisionType.CLUSTER:
                    trajectory = self.active_trajectories.get(key)
                    if trajectory is None:
                        raise RuntimeError(f"Cannot find out which trajectory of attempt {key}")

                    if (
                        decision.alloc_mask is None
                        or decision.forward_mask is None
                        or decision.alloc_delta_f is None
                        or decision.current_cluster is None
                        or decision.q_j is None
                        or decision.visited_flags is None
                    ):
                        raise RuntimeError("Cluster decision lacks of variables for Actor/Critic")

                    visited_flags = torch.as_tensor(
                        decision.visited_flags, dtype=torch.float32, device=device,
                    )
                    alloc_delta_f = torch.as_tensor(
                        decision.alloc_delta_f, dtype=torch.float32, device=device,
                    )

                    logits = self.policies["cluster_actor"](
                        node_features,
                        cluster_stats,
                        job_features,
                        p_tilde,
                        current_cluster=decision.current_cluster,
                        q_j=decision.q_j,
                        visited_flags=visited_flags,
                        alloc_delta_f=alloc_delta_f,
                    )
                    value = self.policies["cluster_critic"](
                        node_features,
                        cluster_stats,
                        job_features,
                        p_tilde,
                        current_cluster=decision.current_cluster,
                        q_j=decision.q_j,
                        visited_flags=visited_flags,
                    )

                    action_mask = list(decision.alloc_mask) + list(decision.forward_mask)
                    distribution = masked_distribution(logits, action_mask)
                    action_index = select_action_index(
                        distribution,
                        deterministic=False,
                        generator=self.cluster_rng,
                    )
                    action_number = int(action_index.item())
                    log_prob = float(distribution.log_prob(action_index).item())
                    value_pred = float(value.item())

                    if action_number < len(decision.alloc_mask):
                        action = SchedulingAction.allocate(action_number)
                    else:
                        forward_index = action_number - len(decision.alloc_mask)
                        action = SchedulingAction.forward(forward_index)

                    policy_id = PolicyId.CLUSTER_SHARED
                    transition = Transition(
                        policy_id=policy_id,
                        episode_id=decision.episode_id,
                        attempt_id=decision.attempt_id,
                        job_id=decision.job_id,
                        actor_observation=decision,
                        critic_state=decision,
                        action_mask=action_mask,
                        action=action_number,
                        log_prob=log_prob,
                        value_pred=value_pred,
                    )
                    trajectory.cluster_steps.append(transition)
                else:
                    raise RuntimeError("Invalid DecisionType")
            result = sim.apply_action(action)

            if result.status == PlacementStatus.INVALID:
                raise InvalidActionError(f"Invalid action at attempt {decision.attempt_id}: {result.error}")

            if action.action_type == ActionType.FORWARD:
                trajectory.cluster_steps[-1].reward = cluster_forward_reward(
                    result, self.cfg.reward,
                )

            if action.action_type == ActionType.ALLOCATE:
                if result.final_cluster is None or result.placement_cost is None:
                    raise RuntimeError("ALLOCATE lacks of final_cluster or placement_cost")
                names = cluster_stats_names(self.cfg.env.gpu_per_node)
                c_star_index = names.index("c_star")
                eligible_index = names.index("v_eligible")

                management_transition = trajectory.management
                if management_transition is None:
                    raise RuntimeError("Trajectory lacks of Management transition")

                management_decision = management_transition.actor_observation
                initial_cluster = management_transition.action
                initial_cluster_stats = management_decision.cluster_stats[initial_cluster]

                initial_c_star = None
                if initial_cluster_stats[eligible_index] > 0:
                    initial_c_star = initial_cluster_stats[c_star_index]

                self.batch_allocation_costs.append(
                    (initial_c_star, result.placement_cost)
                )

                utilization_index = names.index("u")
                utilizations = [
                    row[utilization_index]
                    for row in decision.cluster_stats
                ]
                gpu_req = round(
                    decision.job_features[0] * self.cfg.env.gpu_per_node
                )
                raw_delta_l = formulas.delta_l(
                    utilizations,
                    result.final_cluster,
                    gpu_req,
                    self.cfg.env.cluster_gpus,
                )
                normalized_delta_l = raw_delta_l / max(
                    self.cfg.frag.l_scale,
                    self.cfg.frag.epsilon_l,
                )
                self.batch_clipped_delta_l_flags.append(
                    abs(normalized_delta_l) > 1.0
                )
                close_job_trajectory(trajectory, result, self.cfg.reward)
                append_completed_trajectory(
                    trajectory,
                    self.management_buffer,
                    self.cluster_buffer,
                    self.cfg.reward,
                )
                del self.active_trajectories[key]
                completed_attempts += 1
        return completed_attempts


    def train_one_update(self, sim) -> Dict[str, Optional[float]]:
        import torch
        import torch.nn.functional as F

        self.collect_batch(sim)

        management_transitions = self.management_buffer.transitions
        cluster_transitions = self.cluster_buffer.transitions

        if not management_transitions or not cluster_transitions:
            raise RuntimeError("Batch don't have enough transitions")

        bootstrap = shadow.bootstrap_values(
            sim, self.policies, self.cfg, self.management_rng,
        )

        def make_targets(transitions, bootstrap_value):
            rewards = []
            discounts = []
            dones = []
            values = []

            for transition in transitions:
                if transition.reward is None or transition.discount_to_next is None:
                    raise RuntimeError("Transition lacks of reward or discount")

                rewards.append(transition.reward)
                discounts.append(transition.discount_to_next)
                dones.append(transition.terminal)
                values.append(transition.value_pred)

            return torch.as_tensor(
                n_step_targets(
                    rewards=rewards,
                    discounts=discounts,
                    dones=dones,
                    values=values,
                    bootstrap=0.0 if bootstrap_value is None else bootstrap_value,
                    n=self.cfg.training.n_step_horizon,
                ),
                dtype=torch.float32,
                device=self.cfg.training.device,
            )

        management_targets = make_targets(management_transitions,bootstrap.management)
        cluster_targets = make_targets(cluster_transitions, bootstrap.cluster)

        management_log_probs = []
        management_entropies = []
        management_values = []

        for transition in management_transitions:
            decision = transition.actor_observation
            node_features = torch.as_tensor(
                decision.node_features, dtype=torch.float32, device=self.cfg.training.device,
            )
            cluster_stats = torch.as_tensor(
                decision.cluster_stats, dtype=torch.float32, device=self.cfg.training.device,
            )
            job_features = torch.as_tensor(
                decision.job_features, dtype=torch.float32, device=self.cfg.training.device,
            )
            p_tilde = torch.as_tensor(
                decision.p_tilde, dtype=torch.float32, device=self.cfg.training.device,
            )

            logits = self.policies["management_actor"](
                node_features, cluster_stats, job_features,
            )
            distribution = masked_distribution(logits, transition.action_mask)
            action = torch.tensor(
                transition.action, dtype=torch.long, device=self.cfg.training.device,
            )

            management_log_probs.append(distribution.log_prob(action))
            management_entropies.append(distribution.entropy())
            management_values.append(
                self.policies["management_critic"](
                    node_features, cluster_stats, job_features, p_tilde,
                )
            )
        cluster_log_probs = []
        cluster_entropies = []
        cluster_values = []

        for transition in cluster_transitions:
            decision = transition.actor_observation
            node_features = torch.as_tensor(
                decision.node_features, dtype=torch.float32, device=self.cfg.training.device,
            )
            cluster_stats = torch.as_tensor(
                decision.cluster_stats, dtype=torch.float32, device=self.cfg.training.device,
            )
            job_features = torch.as_tensor(
                decision.job_features, dtype=torch.float32, device=self.cfg.training.device,
            )
            p_tilde = torch.as_tensor(
                decision.p_tilde, dtype=torch.float32, device=self.cfg.training.device,
            )
            visited_flags = torch.as_tensor(
                decision.visited_flags, dtype=torch.float32, device=self.cfg.training.device,
            )
            alloc_delta_f = torch.as_tensor(
                decision.alloc_delta_f, dtype=torch.float32, device=self.cfg.training.device,
            )

            logits = self.policies["cluster_actor"](
                node_features,
                cluster_stats,
                job_features,
                p_tilde,
                current_cluster=decision.current_cluster,
                q_j=decision.q_j,
                visited_flags=visited_flags,
                alloc_delta_f=alloc_delta_f,
            )
            distribution = masked_distribution(logits, transition.action_mask)
            action = torch.tensor(
                transition.action, dtype=torch.long, device=self.cfg.training.device,
            )

            cluster_log_probs.append(distribution.log_prob(action))
            cluster_entropies.append(distribution.entropy())
            cluster_values.append(
                self.policies["cluster_critic"](
                    node_features,
                    cluster_stats,
                    job_features,
                    p_tilde,
                    current_cluster=decision.current_cluster,
                    q_j=decision.q_j,
                    visited_flags=visited_flags,
                )
            )
        management_values = torch.stack(management_values)
        cluster_values = torch.stack(cluster_values)
        management_log_probs = torch.stack(management_log_probs)
        cluster_log_probs = torch.stack(cluster_log_probs)
        management_entropies = torch.stack(management_entropies)
        cluster_entropies = torch.stack(cluster_entropies)

        management_advantages = management_targets - management_values.detach()
        cluster_advantages = cluster_targets - cluster_values.detach()

        management_actor_loss = -(management_log_probs*management_advantages).mean() - self.cfg.training.entropy_coef * management_entropies.mean()
        management_critic_loss = F.mse_loss(management_values, management_targets)

        cluster_actor_loss = -(cluster_log_probs * cluster_advantages).mean() - self.cfg.training.entropy_coef * cluster_entropies.mean()
        cluster_critic_loss = F.mse_loss(cluster_values, cluster_targets)

        optimizers = (
            self.management_actor_optimizer,
            self.management_critic_optimizer,
            self.cluster_actor_optimizer,
            self.cluster_critic_optimizer,
        )
        for optimizer in optimizers:
            optimizer.zero_grad()
        management_loss = (
            management_actor_loss
            + self.cfg.training.value_coef * management_critic_loss
        )
        cluster_loss = (
            cluster_actor_loss
            + self.cfg.training.value_coef * cluster_critic_loss
        )

        management_loss.backward()
        cluster_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policies["management_actor"].parameters(),
            self.cfg.training.grad_clip_norm,
        )
        torch.nn.utils.clip_grad_norm_(
            self.policies["management_critic"].parameters(),
            self.cfg.training.grad_clip_norm,
        )
        torch.nn.utils.clip_grad_norm_(
            self.policies["cluster_actor"].parameters(),
            self.cfg.training.grad_clip_norm,
        )
        torch.nn.utils.clip_grad_norm_(
            self.policies["cluster_critic"].parameters(),
            self.cfg.training.grad_clip_norm,
        )
        self.management_actor_optimizer.step()
        self.management_critic_optimizer.step()
        self.cluster_actor_optimizer.step()
        self.cluster_critic_optimizer.step()

        self.policy_version += 1

        diagnostics = training_diagnostics(
            management_targets=management_targets.detach().cpu().tolist(),
            management_predictions=management_values.detach().cpu().tolist(),
            cluster_targets=cluster_targets.detach().cpu().tolist(),
            cluster_predictions=cluster_values.detach().cpu().tolist(),
            management_entropies=management_entropies.detach().cpu().tolist(),
            cluster_entropies=cluster_entropies.detach().cpu().tolist(),
            management_transitions=management_transitions,
            cluster_transitions=cluster_transitions,
            clipped_delta_l_flags=self.batch_clipped_delta_l_flags,
            allocation_costs=self.batch_allocation_costs,
        )

        return {
            **diagnostics,
            "management_actor_loss": float(management_actor_loss.detach().item()),
            "management_critic_loss": float(management_critic_loss.detach().item()),
            "cluster_actor_loss": float(cluster_actor_loss.detach().item()),
            "cluster_critic_loss": float(cluster_critic_loss.detach().item()),
            "completed_attempts": float(len(management_transitions)),
            "policy_version": float(self.policy_version),
        }
