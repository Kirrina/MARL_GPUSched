"""Hai phia kien truc CHI duoc import contracts/ va goi cung phia (CONTRIBUTING.md). Test nay chay trong CI."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "gpusched"
GROUP_A = {"sim", "baselines", "calibration"}      # phia Environment
GROUP_B = {"learning", "workload", "eval"}          # phia Learning


def _top_imports(py: Path):
    pkg = list(py.relative_to(ROOT).parts[:-1])          # vd ["sim"] hoac ["learning","networks"]
    tree = ast.parse(py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[0] == "gpusched" and len(parts) > 1:
                    yield parts[1]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                parts = (node.module or "").split(".")
                if parts[0] == "gpusched":
                    if len(parts) > 1:
                        yield parts[1]
                    else:
                        yield from (a.name for a in node.names)
            else:
                base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                absmod = base + (node.module.split(".") if node.module else [])
                if absmod:
                    yield absmod[0]
                else:
                    yield from (a.name for a in node.names)


def _violations(own: set, forbidden: set):
    bad = []
    for sub in own:
        for py in (ROOT / sub).rglob("*.py"):
            for top in set(_top_imports(py)) & forbidden:
                bad.append(f"{py.relative_to(ROOT)} import {top}")
    return bad


def test_environment_khong_import_learning():
    assert _violations(GROUP_A, GROUP_B | {"experiments"}) == []


def test_learning_khong_import_environment():
    assert _violations(GROUP_B, GROUP_A | {"experiments"}) == []


def test_contracts_chi_dung_thu_vien_chuan():
    assert _violations({"contracts"}, GROUP_A | GROUP_B | {"experiments"}) == []
