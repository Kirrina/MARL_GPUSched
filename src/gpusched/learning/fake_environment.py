"""Cum 0 - T0.3 | FakeEnvironment (mock phia Environment) | Cam nang: B2 "chay tren fake" | Test: tests/learning/test_fake_environment.py
Cho phia Learning lam viec (Cum 1-3) khi simulator that chua co. Implement contracts.protocols.SimulatorAPI.

TODO(C0):
  [ ] Sinh chuoi MANAGEMENT -> CLUSTER* (co ca Forward forced/proactive) -> ALLOCATE dung state machine, dung RNG rieng.
  [ ] DecisionPoint ngau nhien hoa tu contracts.examples nhung qua check_decision_point (eligible/visited/mask nhat quan,
      co cluster khong eligible voi C* = C_STAR_SENTINEL).
  [ ] PlacementResult nhat quan (forward_index, is_forced, placement_cost, initial/final cluster, job_id, attempt_id).
  [ ] clone() / state_fingerprint() dung hop dong (check_clone_contract tra []). Mau: tests/contracts/fake_sim.py.
"""


from __future__ import annotations
import copy
import hashlib
import random
from typing import Sequence, Union
from dataclasses import replace

from ..contracts.config import ExperimentConfig
from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal, C_STAR_SENTINEL
from ..contracts.workload_file import JobRecord
from ..contracts.enums import ActionType, PlacementStatus, DecisionType
from ..contracts.examples import example_cluster_decision, example_management_decision
from ..contracts.validators import check_action


class FakeEnvironment:
    def __init__(self, cfg: ExperimentConfig, seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.is_shadow = False

    def _cluster_decision(self, decision: DecisionPoint, cluster: int, visited: list[float]) -> DecisionPoint:
        job = self._jobs[self._job_index]
        example = example_cluster_decision(
            env = self.cfg.env,
            frag = self.cfg.frag,
            current_cluster = cluster,
            gpu = job.gpu_req,
            cpu = job.cpu_req,
            ram = job.ram_req,
        )
        assert example.alloc_delta_f is not None

        alloc_mask = list(decision.eligible_nodes[cluster])
        forward_count = int(sum(visited)) - 1

        return replace(
            decision,
            decision_type = DecisionType.CLUSTER,
            management_mask = None,
            current_cluster = cluster,
            q_j = forward_count / self.cfg.env.forward_count_max,
            visited_flags = visited,
            alloc_mask = alloc_mask,
            alloc_delta_f = [
                delta if eligible else 0.0
                for delta, eligible in zip(example.alloc_delta_f, alloc_mask)
            ],
            forward_mask = [
                flag == 0.0 and any(row)
                for flag, row in zip(visited, decision.eligible_nodes)
            ] 
        ) 


    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None:
        self._jobs = list(jobs)
        self._episode_id = episode_id
        self._job_index = 0
        self._attempt_id = 0
        self._decision = None
        self._initial_cluster = None
        self._rng = random.Random(self.seed)


    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        if self._decision is not None:
            return self._decision

        if self._job_index >= len(self._jobs):
            last_arrival = self._jobs[-1].arrival_time if self._jobs else 0.0
            return Terminal(episode_id=self._episode_id, sim_time=last_arrival)

        job = self._jobs[self._job_index]
        self._decision = example_management_decision(
            env=self.cfg.env,
            frag=self.cfg.frag,
            gpu=job.gpu_req,
            cpu=job.cpu_req,
            ram=job.ram_req,
            episode_id=self._episode_id,
            attempt_id=self._attempt_id,
            job_id=job.job_id,
        )
        self._decision.sim_time = job.arrival_time

        decision  = self._decision
        blocked_cluster = self._rng.randrange(self.cfg.env.num_clusters)

        for cluster, row in enumerate(decision.eligible_nodes):
            if cluster == blocked_cluster:
                row[:] = [False] * len(row)
            else:
                row[:] = [self._rng.choice((True, False)) for _ in row]
                if not any(row):
                    row[self._rng.randrange(len(row))] = True


            for node, eligible in enumerate(row):
                if not eligible:
                    decision.node_features[cluster][node][1] = 0.0

            stats = decision.cluster_stats[cluster]
            stats[-3] = sum(row) / len(row)
            stats[-1] = float(any(row))
            if not any(row):
                stats[-2] = C_STAR_SENTINEL    
        return self._decision

    def apply_action(self, action: SchedulingAction) -> PlacementResult:
        decision = self._decision
        if decision is None:
            return PlacementResult(
                status=PlacementStatus.INVALID,
                kind=action.action_type,
                error="No pending decision",
            )

        errors = check_action(decision, action)
        if errors:
            return PlacementResult(
                status=PlacementStatus.INVALID,
                kind=action.action_type,
                error=errors[0],
                job_id=decision.job_id,
                attempt_id=decision.attempt_id,
            )

        if action.action_type == ActionType.SELECT_CLUSTER:
            #job = self._jobs[self._job_index]
            cluster = action.cluster
            assert cluster is not None 
            visited = [0.0] * self.cfg.env.num_clusters
            visited[cluster] = 1.0
            self._decision = self._cluster_decision(decision, cluster, visited)
            self._initial_cluster = cluster
            
            
            return PlacementResult(
                status=PlacementStatus.OK,
                kind=action.action_type,
                job_id=decision.job_id,
                attempt_id=decision.attempt_id,
                initial_cluster=cluster,
            )

        if action.action_type == ActionType.FORWARD:
            target = action.cluster
            assert target is not None and decision.visited_flags is not None

            is_forced = not any(decision.alloc_mask or [])
            visited = decision.visited_flags.copy()
            visited[target] = 1.0
            self._decision = self._cluster_decision(decision, target, visited)

            return PlacementResult(
                status=PlacementStatus.OK,
                kind=action.action_type,
                job_id=decision.job_id,
                attempt_id=decision.attempt_id,
                initial_cluster=self._initial_cluster,
                forward_index = int(sum(visited)) - 1,
                is_forced = is_forced,
            )

        # Sau seclect cluster và forward action hợp lệ ở đây là ALLOCATE.
        cluster = decision.current_cluster
        assert cluster is not None
        cost = decision.cluster_stats[cluster][-2]  # c_star

        self._job_index += 1
        self._attempt_id += 1
        self._decision = None

        return PlacementResult(
            status=PlacementStatus.OK,
            kind=action.action_type,
            job_id=decision.job_id,
            attempt_id=decision.attempt_id,
            initial_cluster=self._initial_cluster,
            final_cluster=cluster,
            final_node=action.node_index,
            placement_cost=cost,
            attempt_closed=True,
        )
    def clone(self) -> "FakeEnvironment":
        cloned = copy.deepcopy(self)
        cloned.is_shadow = True
        return cloned

    def state_fingerprint(self) -> str:
        state = (
        self.cfg,
        self.seed,
        self._jobs,
        self._episode_id,
        self._job_index,
        self._attempt_id,
        self._initial_cluster,
        self._decision,
        self._rng.getstate(),
        )
        return hashlib.sha256(repr(state).encode("utf-8")).hexdigest()
