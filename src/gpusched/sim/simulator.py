"""Cum 3 - T3.2, T3.3 | EventSimulator (implements contracts.protocols.SimulatorAPI) | Cam nang: phieu A2, A3
Spec: A01-A04, D08, D09, TR01 | Test: TST03, TST12 (tich hop), TST21, TST22, chay het mot episode

Moi timestamp xu ly COMPLETE, sau do ARRIVAL va mot luot quet hang doi (D08, D09).
Gate mo attempt, apply_action xu ly quyet dinh va Event Log ghi lai su kien C3.
clone() sao chep trang thai dang chay va dung NullEventLog. state_fingerprint()
tinh SHA-256 tu trang thai mo phong de so sanh ban goc va ban sao.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from typing import Sequence, Union
from copy import deepcopy

from ..contracts.config import ExperimentConfig
from ..contracts.decision import DecisionPoint, PlacementResult, SchedulingAction, Terminal
from ..contracts.workload_file import JobRecord
from ..contracts.env_schema import Job
from ..contracts.event_log import EventRecord, NullEventLog
from ..contracts.enums import JobStatus, ActionType, PlacementStatus, EventType
from .cost import CostFeatureCalculator
from .events import EventPriority, EventQueue, ExecutionManager
from .models import ResourceModel
from .observations import ObservationBuilder
from .attempt import AttemptState, apply
from .queue import ManagementGate, Outcome, QueueController


class EventSimulator:
    def __init__(self, cfg: ExperimentConfig, event_log=None):
        self.cfg = cfg
        self.is_shadow = False
        self.event_log = event_log

    def _write_event(self, record: EventRecord) -> None:
        if self.event_log is None:
            return

        if record.event_type in (EventType.DEFER, EventType.SELECT_CLUSTER):
            assert record.job_id is not None
            job = self._jobs[record.job_id]
            n_g, n_blocked, ratio = self._cost.blocking(self._model, job)
            record.n_g = n_g
            record.n_blocked = n_blocked
            record.cpu_ram_blocked_ratio = ratio

        self.event_log.write(record)

    def reset(self, jobs: Sequence[JobRecord], episode_id: int = 0) -> None:
        env = self.cfg.env
        frag = self.cfg.frag

        self._episode_id = episode_id
        self._now  = 0.0
        self._next_attempt_id = 0
        self._attempt = None
        self._decision = None
        self._sweep_active = False

        self._jobs = {record.job_id: Job.from_record(record) for record in jobs}
        self._model = ResourceModel(env)
        self._events = EventQueue()
        self._queue = QueueController(env, self._jobs)
        self._cost = CostFeatureCalculator(env,frag)
        self._observation = ObservationBuilder(env, frag, self._cost)
        self._execution = ExecutionManager(self._model, self._events)

        for job in self._jobs.values():
            self._events.push(job.arrival_time, EventPriority.ARRIVAL, job.job_id)

    def _process_next_event_batch(self) -> bool:
        batch = self._events.pop_batch()
        if not batch:
            return False

        self._now = batch[0].time

        # Cùng timestamp
        for event in batch:
            job = self._jobs[event.job_id]

            if event.priority == EventPriority.COMPLETE:
                cluster, node, gpu_free = self._execution.finish(event)
                job.status = JobStatus.COMPLETED
                self._write_event(EventRecord(
                    self._now, EventType.COMPLETE, job_id=job.job_id,
                    cluster=cluster, node=node, gpu_free_after=gpu_free,
                ))
            elif event.priority == EventPriority.ARRIVAL:
                self._queue.enqueue(job.job_id)
                self._cost.on_arrival(job.gpu_req)
                self._write_event(EventRecord(
                    self._now, EventType.ARRIVAL, job_id=job.job_id
                ))

        # Mở đúng một lượt quét sau khi xử lý hết event tại timestamp này.
        self._queue.begin_sweep()
        self._sweep_active = True
        return True

    def run_until_next_decision(self) -> Union[DecisionPoint, Terminal]:
        if self._decision is not None:
            return self._decision

        while True:
            if not self._sweep_active and not self._process_next_event_batch():
                if self._queue.state.order:
                    raise RuntimeError("Event queue exhausted while jobs are still waiting")
                return Terminal(episode_id=self._episode_id, sim_time=self._now)

            job_id = self._queue.next_job()
            if job_id is None:
                self._sweep_active = False
                continue

            job = self._jobs[job_id]

            if not ManagementGate.globally_eligible(self._model,job):
                if ManagementGate.impossible_even_when_empty(self._model, job):
                    outcome = Outcome.UNSCHEDULABLE
                else:
                    outcome = Outcome.INELIGIBLE

                for event in self._queue.report(job_id, outcome, self._now):
                    self._write_event(event)
                continue

            waiting = self._queue.waiting_gpu_reqs(exclude=job_id)
            p_tilde = self._cost.snapshot_p_tilde(waiting)
            candidates = self._cost.candidate_costs(job, self._model, p_tilde)

            attempt_id = self._next_attempt_id
            self._next_attempt_id += 1
            self._attempt = AttemptState(job_id, attempt_id, p_tilde)
            job.status = JobStatus.SCHEDULING

            self._decision = self._observation.build_management(
                self._model, job, p_tilde, candidates,
                episode_id=self._episode_id,
                attempt_id=attempt_id,
                sim_time=self._now,
            )

            return self._decision


    def apply_action(self, action: SchedulingAction) -> PlacementResult:
        state = self._attempt
        decision = self._decision
        if state is None or decision is None:
            return PlacementResult(
                status = PlacementStatus.INVALID,
                kind = action.action_type,
                error = "No pending decision"
            )

        result = apply(state, decision, action)
        if result.status == PlacementStatus.INVALID:
            return result

        job = self._jobs[state.job_id]
        candidates = self._cost.candidate_costs(job, self._model, state.p_tilde)

        if result.kind == ActionType.ALLOCATE:
            cluster = result.final_cluster
            node = result.final_node
            assert cluster is not None and node is not None

            result.delta_f_hat, result.delta_l_hat, result.placement_cost = candidates[cluster, node]
            self._execution.start(job, cluster, node, self._now)
            job.status = JobStatus.RUNNING
            self._write_event(EventRecord(
                self._now, EventType.ALLOCATE, job_id=job.job_id,
                cluster=cluster, node=node,
                gpu_free_after=self._model.clusters[cluster].nodes[node].gpu_free,
                initial_cluster=result.initial_cluster,
                placement_cost=result.placement_cost,
            ))

            for event in self._queue.report(job.job_id, Outcome.ALLOCATED, self._now):
                self._write_event(event)
            self._attempt = None
            self._decision = None
        else:
            assert state.current_cluster is not None
            has_cluster_action = any(
                cluster == state.current_cluster or not state.visited[cluster]
                for cluster, _ in candidates
            )
            extra = {}
            if has_cluster_action:
                self._decision = self._observation.build_cluster(
                    self._model, job, state.p_tilde, candidates,
                    current=state.current_cluster,
                    visited=state.visited,
                    forward_count=state.forward_count,
                    episode_id=self._episode_id,
                    attempt_id=state.attempt_id,
                    sim_time=self._now,
                )
            else:
                # MASK06: a valid synchronous attempt always has a next action.
                result.requeued = self._queue.requeue_attempt(job.job_id)
                result.attempt_closed = True
                self._attempt = None
                self._decision = None
                extra = {"requeued": result.requeued, "retry_count": job.retry_count,
                         "retry_exhausted": not result.requeued}
            event_type = (
                EventType.SELECT_CLUSTER if result.kind == ActionType.SELECT_CLUSTER
                else EventType.FORWARD
            )
            self._write_event(EventRecord(
                self._now, event_type, job_id=job.job_id,
                cluster=state.current_cluster,
                initial_cluster=result.initial_cluster,
                forward_index=result.forward_index,
                is_forced=result.is_forced,
                extra=extra,
            ))
            if result.attempt_closed and not result.requeued:
                raise RuntimeError(f"Scheduling retries exhausted for job {job.job_id}")
        return result


    def clone(self) -> "EventSimulator":
        shadow_log = NullEventLog()
        memo = {}

        if self.event_log is not None:
            memo[id(self.event_log)] = shadow_log

        shadow = deepcopy(self, memo)
        shadow.event_log = shadow_log
        shadow.is_shadow = True
        return shadow

    def state_fingerprint(self) -> str:
        state = {
            "env": asdict(self.cfg.env),
            "frag": asdict(self.cfg.frag),
            "episode_id": self._episode_id,
            "now": self._now,
            "next_attempt_id": self._next_attempt_id,
            "sweep_active": self._sweep_active,
            "jobs": {job_id: asdict(job) for job_id, job in self._jobs.items()},
            "clusters": [asdict(cluster) for cluster in self._model.clusters],
            "owner": self._model.owner,
            "events": [asdict(event) for event in sorted(self._events._heap)],
            "event_seq": self._events._seq,
            "queue": asdict(self._queue.state),
            "sweep_order": self._queue._sweep_order,
            "sweep_index": self._queue._sweep_index,
            "ema": self._cost.p,
            "attempt": asdict(self._attempt) if self._attempt is not None else None,
            "decision": asdict(self._decision) if self._decision is not None else None,
        }

        payload = json.dumps(state, sort_keys=True, separators=(",",":"))

        return sha256(payload.encode("utf-8")).hexdigest()
