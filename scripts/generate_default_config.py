"""Tao lai configs/v1_default.json tu gia tri mac dinh trong contracts/config.py.
Chay:  python scripts/generate_default_config.py"""
from pathlib import Path

from gpusched.contracts.config import ExperimentConfig

out = Path(__file__).resolve().parents[1] / "configs" / "v1_default.json"
ExperimentConfig().save(out)
print("wrote", out)
