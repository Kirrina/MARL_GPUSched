"""Bo kiem tra hop dong clone() (Quyet dinh 2). tests/sim/test_simulator.py goi (Cum 3); contract test tu kiem bang fake sim.

check_clone_contract(...) tra ve danh sach loi (rong = dat). Dung scheduler TAT DINH va KHONG co
trang thai (vi du FirstFit) de so sanh duoc.
"""
from __future__ import annotations

from typing import Callable, List, Sequence

from .decision import DecisionPoint
from .protocols import Scheduler, SimulatorAPI
from .runner import run_episode
from .workload_file import JobRecord


def check_clone_contract(make_sim: Callable[[], SimulatorAPI], make_scheduler: Callable[[], Scheduler],
                         jobs: Sequence[JobRecord], warmup_decisions: int = 20) -> List[str]:
    errs: List[str] = []
    sim = make_sim()
    sim.reset(jobs, episode_id=0)
    sched = make_scheduler()
    sched.reset(0)
    for _ in range(warmup_decisions):                      # dua sim toi giua episode
        out = sim.run_until_next_decision()
        if not isinstance(out, DecisionPoint):
            return ["warmup_decisions qua lon: episode da ket thuc"]
        sim.apply_action(sched.select_action(out))
    fp0 = sim.state_fingerprint()

    s1 = sim.clone()
    if not s1.is_shadow:
        errs.append("clone phai co is_shadow=True")
    if sim.is_shadow:
        errs.append("simulator that khong duoc co is_shadow=True")
    if s1.state_fingerprint() != fp0:
        errs.append("clone khong sao chep dung trang thai (fingerprint khac)")
    t1, _ = run_episode(s1, _fresh(make_scheduler))
    if sim.state_fingerprint() != fp0:
        errs.append("chay shadow lam THAY DOI simulator that (chia se mutable state?)")

    s2 = sim.clone()
    run_episode(s2, _fresh(make_scheduler))
    if s1.state_fingerprint() != s2.state_fingerprint():
        errs.append("hai clone cung diem ra ket qua khac nhau (RNG/trang thai khong duoc copy)")

    run_episode(sim, _fresh(make_scheduler))
    if sim.state_fingerprint() != s1.state_fingerprint():
        errs.append("simulator that sau khi clone di khac shadow (clone lam lech tien trinh)")
    return errs


def _fresh(make_scheduler: Callable[[], Scheduler]) -> Scheduler:
    s = make_scheduler()
    s.reset(0)
    return s
