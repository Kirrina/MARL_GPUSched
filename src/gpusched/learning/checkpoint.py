"""Cum 5 - T5.4 | Checkpoint | Cam nang: phieu B3d/A.15 | Spec: TR14, EV11 | Test: TST20
"""
from __future__ import annotations

import math
from pathlib import Path
import os
import tempfile
from typing import Any, Dict

F_EVAL_TIE_TOLERANCE = 1e-6


def _get_validation_metrics(metadata: Dict[str, Any]) -> Dict[str, float]:
    metrics = metadata.get("validation_metrics")
    if not isinstance(metrics, dict):
        raise ValueError("metadata must have validation_metrics dict.")

    required = (
        "f_eval",
        "feasibility_rate",
        "deadlock_rate",
        "waiting_mean",
        "waiting_p95",
    )
    missing = [name for name in required if name not in metrics]
    if missing:
        raise ValueError(f"validation_metrics lacks of: {', '.join(missing)}")

    values: Dict[str, float] = {}
    for name in required:
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"validation_metrics[{name!r}] have to be finite number.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"validation_metrics[{name!r}] have to be finite number.")
        values[name] = numeric_value

    for name in ("feasibility_rate", "deadlock_rate"):
        if not 0.0 <= values[name] <= 1.0:
            raise ValueError(f"validation_metrics[{name!r}] have to lie between [0, 1].")
    for name in ("f_eval", "waiting_mean", "waiting_p95"):
        if values[name] < 0.0:
            raise ValueError(f"validation_metrics[{name!r}] >= 0.")

    return values


def _is_better_validation(candidate: Dict[str, float], incumbent: Dict[str, float]) -> bool:
    f_eval_difference = candidate["f_eval"] - incumbent["f_eval"]
    if abs(f_eval_difference) > F_EVAL_TIE_TOLERANCE:
        return f_eval_difference < 0.0

    for name, higher_is_better in (
        ("feasibility_rate", True),
        ("deadlock_rate", False),
        ("waiting_mean", False),
        ("waiting_p95", False),
    ):
        if candidate[name] != incumbent[name]:
            if higher_is_better:
                return candidate[name] > incumbent[name]
            return candidate[name] < incumbent[name]

    return False


def save_checkpoint(path: str | Path, *, training_state: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    import torch
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "training_state": training_state,
        "metadata": metadata,
    }

    with tempfile.NamedTemporaryFile(
        dir = checkpoint_path.parent,
        prefix=f"{checkpoint_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def save_best_checkpoint(
    path: str | Path,
    *,
    training_state: Dict[str, Any],
    metadata: Dict[str, Any],
) -> bool:
    """Save only when validation is better; return whether this call wrote the checkpoint."""
    candidate_metrics = _get_validation_metrics(metadata)
    checkpoint_path = Path(path)

    if checkpoint_path.exists():
        incumbent = load_checkpoint(checkpoint_path)
        incumbent_metrics = _get_validation_metrics(incumbent["metadata"])
        if not _is_better_validation(candidate_metrics, incumbent_metrics):
            return False

    save_checkpoint(
        checkpoint_path,
        training_state=training_state,
        metadata=metadata,
    )
    return True


def load_checkpoint(path: str | Path) -> Dict[str, Any]:
    import torch

    checkpoint_path = Path(path)
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError("Checkpoint phải là dict.")

    if "training_state" not in payload or "metadata" not in payload:
        raise ValueError("Checkpoint thiếu training_state hoặc metadata.")

    if not isinstance(payload["training_state"], dict):
        raise ValueError("training_state trong checkpoint phải là dict.")

    if not isinstance(payload["metadata"], dict):
        raise ValueError("metadata trong checkpoint phải là dict.")

    return payload
