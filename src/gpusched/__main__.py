"""CLI nho:  python -m gpusched status   |   python -m gpusched todo 2

status : dem so cho con TODO(Cx) trong src/ va so test con skip theo tung cum.
todo N : liet ke file/dong con TODO cua Cum N.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS = ROOT.parents[1] / "tests"
TODO_RE = re.compile(r"TODO\(C(\d)")
SKIP_RE = re.compile(r'reason="Cum (\d)')
NAMES = {0: "Hop dong & mock (IC0)", 1: "Tai nguyen & du lieu", 2: "Cost, quan sat, Gate, mang",
         3: "Simulator & rollout", 4: "Baseline & danh gia (IC1)", 5: "Huan luyen end-to-end (IC2)",
         6: "Philly & thuc nghiem (IC3)"}


def _scan(base: Path, pattern: re.Pattern) -> dict:
    hits = defaultdict(list)
    if not base.exists():
        return hits
    for py in sorted(base.rglob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            for m in pattern.finditer(line):
                hits[int(m.group(1))].append(f"{py.relative_to(base.parent)}:{i}")
    return hits


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    todos, skips = _scan(ROOT, TODO_RE), _scan(TESTS, SKIP_RE)
    if cmd == "status":
        print(f"{'Cum':<5}{'Noi dung':<32}{'TODO src':>9}{'Test skip':>10}")
        for c in range(7):
            print(f"{c:<5}{NAMES[c]:<32}{len(todos.get(c, [])):>9}{len(skips.get(c, [])):>10}")
        print("Cum dang mo = cum nho nhat con TODO/skip. Chi sang cum sau khi cum truoc = 0/0.")
        return 0
    if cmd == "todo" and len(argv) == 2 and argv[1].isdigit():
        c = int(argv[1])
        for loc in todos.get(c, []) + skips.get(c, []):
            print(loc)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
