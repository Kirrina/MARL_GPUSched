"""FakeSim toi thieu de TU KIEM TRA hop dong (runner, clone_check). KHONG phai simulator that."""
from __future__ import annotations

import copy
import hashlib
import random
from typing import List, Sequence, Union

from gpusched.contracts.config import EnvironmentConfig, FragmentationConfig
from gpusched.contracts.decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from gpusched.contracts.enums import ActionType, PlacementStatus
from gpusched.contracts.examples import example_cluster_decision, example_management_decision
from gpusched.contracts.workload_file import JobRecord

ENV, FRAG = EnvironmentConfig(), FragmentationConfig()


class CounterSim:
    """Moi job: MANAGEMENT -> CLUSTER(allocate). Co RNG de kiem tra clone copy trang thai RNG."""
    SHARE_STATE_BUG = False   # True => clone() chia se list (mo phong loi shallow copy)

    def __init__(self) -> None:
        self.is_shadow = False
        self.reset([])

    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None:
        self.jobs = list(jobs)
        self.i = 0
        self.phase = "need_mgmt"
        self.rng = random.Random(7)
        self.trace: List[int] = []
        self.episode_id = episode_id

    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        if self.i >= len(self.jobs):
            return Terminal(self.episode_id, float(self.i))
        if self.phase == "need_mgmt":
            return example_management_decision(ENV, FRAG, job_id=self.jobs[self.i].job_id)
        return example_cluster_decision(ENV, FRAG, current_cluster=self.cur, job_id=self.jobs[self.i].job_id)

    def apply_action(self, a: SchedulingAction) -> PlacementResult:
        if a.action_type == ActionType.SELECT_CLUSTER:
            self.cur = a.cluster
            self.phase = "need_cluster"
            return PlacementResult(PlacementStatus.OK, a.action_type, initial_cluster=a.cluster)
        self.trace.append(self.rng.randint(0, 10**6))     # tieu thu RNG
        self.i += 1
        self.phase = "need_mgmt"
        return PlacementResult(PlacementStatus.OK, a.action_type, placement_cost=0.1,
                               final_cluster=self.cur, final_node=a.node_index, attempt_closed=True)

    def clone(self) -> "CounterSim":
        c = CounterSim.__new__(CounterSim)
        c.__dict__ = copy.copy(self.__dict__) if self.SHARE_STATE_BUG else copy.deepcopy(self.__dict__)
        c.is_shadow = True
        return c

    def state_fingerprint(self) -> str:
        blob = repr((self.i, self.phase, self.trace, self.rng.getstate(), getattr(self, "cur", None)))
        return hashlib.sha256(blob.encode()).hexdigest()


class BuggySim(CounterSim):
    SHARE_STATE_BUG = True


class FirstFitStub:
    name = "stub"

    def reset(self, seed: int) -> None:
        pass

    def select_action(self, d: DecisionPoint) -> SchedulingAction:
        if d.management_mask is not None:
            return SchedulingAction.select_cluster(0)
        return SchedulingAction.allocate(0)
