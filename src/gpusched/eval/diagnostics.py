from typing import Dict, Optional, Sequence, Tuple


def training_diagnostics(
    *,
    management_targets: Sequence[float],
    management_predictions: Sequence[float],
    cluster_targets: Sequence[float],
    cluster_predictions: Sequence[float],
    management_entropies: Sequence[float],
    cluster_entropies: Sequence[float],
    management_transitions: Sequence,
    cluster_transitions: Sequence,
    clipped_delta_l_flags: Sequence[bool],
    allocation_costs: Sequence[Tuple[Optional[float], float]],
) -> Dict[str, Optional[float]]:
    def mean(values: Sequence[float]) -> Optional[float]:
        if not values:
            return None
        return sum(values) / len(values)

    def explained_variance(
        targets: Sequence[float],
        predictions: Sequence[float],
    ) -> Optional[float]:
        if len(targets) != len(predictions):
            raise ValueError("Targets và predictions phải có cùng số phần tử")
        if not targets:
            return None

        target_mean = mean(targets)
        target_variance = sum(
            (target - target_mean) ** 2 for target in targets
        ) / len(targets)

        if target_variance == 0:
            return None

        errors = [
            target - prediction
            for target, prediction in zip(targets, predictions)
        ]
        error_mean = mean(errors)
        error_variance = sum(
            (error - error_mean) ** 2 for error in errors
        ) / len(errors)

        return 1.0 - error_variance / target_variance

    management_valid_actions = mean([
        float(sum(transition.action_mask))
        for transition in management_transitions
    ])
    cluster_valid_actions = mean([
        float(sum(transition.action_mask))
        for transition in cluster_transitions
    ])

    if cluster_transitions:
        forward_rate = sum(
            transition.action
            >= len(transition.actor_observation.alloc_mask)
            for transition in cluster_transitions
        ) / len(cluster_transitions)
    else:
        forward_rate = None

    clip_rate = mean([
        float(was_clipped)
        for was_clipped in clipped_delta_l_flags
    ])

    valid_cost_pairs = [
        (initial_c_star, final_cost)
        for initial_c_star, final_cost in allocation_costs
        if initial_c_star is not None
    ]

    initial_c_star_mean = mean([
        initial_c_star
        for initial_c_star, _ in valid_cost_pairs
    ])
    final_cost_mean = mean([
        final_cost
        for _, final_cost in valid_cost_pairs
    ])
    cost_change_mean = mean([
        final_cost - initial_c_star
        for initial_c_star, final_cost in valid_cost_pairs
    ])

    return {
        "management_entropy": mean(management_entropies),
        "cluster_entropy": mean(cluster_entropies),
        "management_valid_actions": management_valid_actions,
        "cluster_valid_actions": cluster_valid_actions,
        "management_explained_variance": explained_variance(
            management_targets, management_predictions,
        ),
        "cluster_explained_variance": explained_variance(
            cluster_targets, cluster_predictions,
        ),
        "forward_rate": forward_rate,
        "delta_l_clip_rate": clip_rate,
        "initial_c_star_mean": initial_c_star_mean,
        "final_cost_mean_for_valid_initial": final_cost_mean,
        "final_minus_initial_cost_mean": cost_change_mean,
    }