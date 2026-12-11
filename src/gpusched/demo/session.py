from dataclasses import dataclass
from typing import Union

from ..contracts.decision import (
    DecisionPoint,
    PlacementResult,
    SchedulingAction,
    Terminal,
)

from ..contracts.enums import DecisionType, EventType, JobStatus, PlacementStatus
from ..contracts.event_log import InMemoryEventLog
from ..contracts import formulas
from ..baselines.base import BaselineScheduler
from ..sim.simulator import EventSimulator


@dataclass
class StepFrame:
    step_number: int
    agent_label: str
    decision: DecisionPoint
    action: SchedulingAction
    placement: PlacementResult
    next_state: Union[DecisionPoint, Terminal]


class DemoSession:
    def __init__(self, cfg, scheduler, method_label):
        self.cfg = cfg
        self.scheduler = scheduler
        self.method_label = method_label
        self.uses_agents = not isinstance(scheduler, BaselineScheduler)
        self.simulator = None
        self.current = None
        self.step_number = 0
        self.history = []
        self.progress_history = []
        self.jobs = []
        self.event_log = None
        self.gate_messages = []
        self._gate_processed_records = 0
        self.final_metrics = None
        self.final_metrics_error = None
        self._eval_processed_records = 0
        self._eval_area = 0.0
        self._imbalance_area = 0.0
        self._b4_area = 0.0
        self._eval_last_time = 0.0
        self._eval_p = tuple(cfg.frag.p_init)
        self._eval_free = []
        self._jobs_by_id = {}

    def start(self, jobs, seed=0):
        if not jobs:
            raise ValueError("Workload không có job.")

        self.jobs = list(jobs)
        self.event_log = InMemoryEventLog()
        self.gate_messages = []
        self._gate_processed_records = 0
        self._progress_processed_records = 0
        self._progress_allocated_at = {}
        self._progress_completed_ids = set()
        self._progress_waits = []
        self.simulator = EventSimulator(self.cfg, event_log=self.event_log)
        self.simulator.reset(jobs)
        self.scheduler.reset(seed)
        self._reset_eval_integrator()

        self.step_number = 0
        self.history = []
        self.progress_history = []
        self.final_metrics = None
        self.final_metrics_error = None
        self.current = self.simulator.run_until_next_decision()
        self._capture_gate_messages()
        self._record_progress()
        return self.current

    def step(self):
        if self.simulator is None or self.current is None:
            raise RuntimeError("Hãy bắt đầu phiên trước.")

        if isinstance(self.current, Terminal):
            return None

        decision = self.current
        action = self.scheduler.select_action(decision)
        placement = self.simulator.apply_action(action)

        if placement.status == PlacementStatus.INVALID:
            raise RuntimeError(placement.error or "Action không hợp lệ.")

        if not self.uses_agents:
            agent_label = f"Hệ thống {self.method_label}"
        elif decision.decision_type == DecisionType.MANAGEMENT:
            agent_label = "Management agent"
        else:
            cluster = decision.current_cluster
            agent_label = f"Cluster agent {cluster + 1}"

        self.current = self.simulator.run_until_next_decision()
        self._capture_gate_messages()
        self.step_number += 1

        frame = StepFrame(
            step_number=self.step_number,
            agent_label=agent_label,
            decision=decision,
            action=action,
            placement=placement,
            next_state=self.current,
        )
        self.history.append(frame)
        self._record_progress()
        if isinstance(self.current, Terminal):
            self._calculate_final_metrics()
        return frame

    def run_to_end(self):
        """Chạy liên tục các quyết định cho tới khi phiên đạt trạng thái cuối."""
        if self.simulator is None or self.current is None:
            raise RuntimeError("Hãy bắt đầu phiên trước.")

        while not isinstance(self.current, Terminal):
            self.step()
        return self.current

    def _capture_gate_messages(self):
        """Lấy thông báo Gate mới và ghi nhận job vừa được Gate chuyển tiếp."""
        if self.event_log is None:
            return

        records = self.event_log.records
        for record in records[self._gate_processed_records:]:
            if record.event_type == EventType.DEFER:
                self.gate_messages.append(
                    f"Gate giữ Job #{record.job_id} trong hàng đợi để thử lại."
                )
            elif record.event_type == EventType.UNSCHEDULABLE:
                self.gate_messages.append(
                    f"Gate đánh dấu Job #{record.job_id} không thể xếp vào cluster."
                )
        self._gate_processed_records = len(records)

        # Simulator trả MANAGEMENT khi Gate đã chọn job và chuyển nó tới
        # bước quyết định tiếp theo. Baseline nhận job vào hệ thống xử lý,
        # còn MARL chuyển tới Management agent.
        if (
            isinstance(self.current, DecisionPoint)
            and self.current.decision_type == DecisionType.MANAGEMENT
        ):
            destination = (
                "Management agent"
                if self.uses_agents
                else f"hệ thống {self.method_label}"
            )
            self.gate_messages.append(
                f"Gate cho Job #{self.current.job_id} qua → chuyển đến {destination}."
            )
        self.gate_messages = self.gate_messages[-20:]

    def resource_snapshot(self):
        if self.simulator is None:
            raise RuntimeError("Hãy bắt đầu phiên trước.")

        return [
            {
                "cluster_id": cluster.cluster_id,
                "nodes": [
                    {
                        "node_id": node.node_id,
                        "gpu_used": node.gpu_capacity - node.gpu_free,
                        "gpu_capacity": node.gpu_capacity,
                        "cpu_used": node.cpu_capacity - node.cpu_free,
                        "cpu_capacity": node.cpu_capacity,
                        "ram_used": node.ram_capacity - node.ram_free,
                        "ram_capacity": node.ram_capacity,
                        "running_jobs": node.running_jobs,
                        "running_job_ids": sorted(
                            job_id
                            for job_id, owner in self.simulator._model.owner.items()
                            if owner[0] == cluster.cluster_id and owner[1] == node.node_id
                        ),
                    }
                    for node in cluster.nodes
                ],
            }
            for cluster in self.simulator._model.clusters
        ]

    def schedule_rows(self):
        """Tạo các dòng kết quả cuối cùng, không bao gồm đường đi quyết định."""
        if self.simulator is None or self.event_log is None:
            raise RuntimeError("Hãy bắt đầu phiên trước.")
        if not isinstance(self.current, Terminal):
            raise RuntimeError("Chỉ có thể xuất lịch sau khi phiên đã hoàn tất.")

        allocated = {}
        completed = {}
        for record in self.event_log.records:
            if record.job_id is None:
                continue
            if record.event_type == EventType.ALLOCATE:
                allocated.setdefault(record.job_id, record)
            elif record.event_type == EventType.COMPLETE:
                completed[record.job_id] = record

        rows = []
        for workload_job in sorted(
            self.jobs,
            key=lambda job: (job.arrival_time, job.job_id),
        ):
            job_id = workload_job.job_id
            allocation = allocated.get(job_id)
            completion = completed.get(job_id)
            final_job = self.simulator._jobs[job_id]
            rows.append({
                "method": self.method_label,
                "job_id": job_id,
                "source": workload_job.source_label,
                "arrival_time_s": workload_job.arrival_time,
                "gpu_req": workload_job.gpu_req,
                "cpu_req": workload_job.cpu_req,
                "ram_req_gib": workload_job.ram_req,
                "duration_s": workload_job.duration,
                "final_cluster": allocation.cluster + 1 if allocation else None,
                "final_node": allocation.node + 1 if allocation else None,
                "start_time_s": allocation.time if allocation else None,
                "end_time_s": completion.time if completion else None,
                "status": final_job.status.value,
            })
        return rows

    def progress_snapshot(self):
        if self.simulator is None:
            raise RuntimeError("Hãy bắt đầu phiên trước.")

        nodes = self.resource_snapshot()
        gpu_used = sum(
            node["gpu_used"]
            for cluster in nodes
            for node in cluster["nodes"]
        )
        jobs = list(self.simulator._jobs.values())
        p_eval = self.simulator._cost.p
        f_eval_instant = sum(
            formulas.fragmentation(
                node.gpu_free,
                p_eval,
                self.cfg.workload.gpu_demands,
            )
            for cluster in self.simulator._model.clusters
            for node in cluster.nodes
        )
        current_time = getattr(self.current, "sim_time", self.simulator._now)
        running_f_eval, running_imbalance, running_b4 = self._running_eval_metrics(
            current_time
        )

        records = self.event_log.records
        while (
            self._progress_processed_records < len(records)
            and records[self._progress_processed_records].time <= current_time
        ):
            record = records[self._progress_processed_records]
            if record.event_type == EventType.ALLOCATE and record.job_id is not None:
                if record.job_id not in self._progress_allocated_at:
                    self._progress_allocated_at[record.job_id] = record.time
                    job = self._jobs_by_id[record.job_id]
                    self._progress_waits.append(
                        max(0.0, record.time - job.arrival_time)
                    )
            elif record.event_type == EventType.COMPLETE and record.job_id is not None:
                self._progress_completed_ids.add(record.job_id)
            self._progress_processed_records += 1

        job_count = len(self.jobs)
        free_per_node = [
            node.gpu_free
            for cluster in self.simulator._model.clusters
            for node in cluster.nodes
        ]
        b4_instant = formulas.b4(
            free_per_node,
            self.cfg.env.gpu_per_node,
            self.cfg.evaluation.epsilon_b,
        )

        return {
            "sim_time": current_time,
            "gpu_utilization": gpu_used / self.cfg.env.total_gpus,
            "f_eval_instant": f_eval_instant,
            "f_eval_running_avg": running_f_eval,
            "load_imbalance_running_avg": running_imbalance,
            "feasibility_rate": len(self._progress_allocated_at) / job_count,
            "waiting_mean": (
                sum(self._progress_waits) / len(self._progress_waits)
                if self._progress_waits else None
            ),
            "waiting_p95": (
                formulas.percentile_nearest_rank(self._progress_waits, 0.95)
                if self._progress_waits else None
            ),
            "completed_count": len(self._progress_completed_ids),
            "job_count": job_count,
            "all_completed": len(self._progress_completed_ids) == job_count,
            "b4_instant": b4_instant,
            "b4_running_avg": running_b4,
            "jobs_waiting": sum(
                job.status in (JobStatus.WAITING, JobStatus.SCHEDULING)
                for job in jobs
            ),
            "jobs_running": sum(job.status == JobStatus.RUNNING for job in jobs),
            "jobs_completed": sum(job.status == JobStatus.COMPLETED for job in jobs),
            "jobs_unschedulable": sum(job.status == JobStatus.UNSCHEDULABLE for job in jobs),
            "jobs_total": len(jobs),
        }

    def _record_progress(self):
        self.progress_history.append(self.progress_snapshot())

    def _reset_eval_integrator(self):
        env = self.cfg.env
        self._eval_processed_records = 0
        self._eval_area = 0.0
        self._imbalance_area = 0.0
        self._b4_area = 0.0
        self._eval_last_time = 0.0
        self._eval_p = tuple(self.cfg.frag.p_init)
        self._eval_free = [
            [env.gpu_per_node] * env.nodes_per_cluster
            for _ in range(env.num_clusters)
        ]
        self._jobs_by_id = {job.job_id: job for job in self.jobs}

    def _eval_from_state(self):
        return sum(
            formulas.fragmentation(
                free_gpu,
                self._eval_p,
                self.cfg.workload.gpu_demands,
            )
            for cluster in self._eval_free
            for free_gpu in cluster
        )

    def _load_imbalance_from_state(self):
        cluster_utils = [
            1.0 - sum(cluster_free) /
            (self.cfg.env.nodes_per_cluster * self.cfg.env.gpu_per_node)
            for cluster_free in self._eval_free
        ]
        return formulas.load_imbalance(cluster_utils)

    def _b4_from_state(self):
        return formulas.b4(
            [free_gpu for cluster in self._eval_free for free_gpu in cluster],
            self.cfg.env.gpu_per_node,
            self.cfg.evaluation.epsilon_b,
        )

    def _running_eval_metrics(self, current_time):
        records = self.event_log.records
        while self._eval_processed_records < len(records):
            record = records[self._eval_processed_records]
            if record.time > current_time:
                break

            event_time = max(self._eval_last_time, record.time)
            elapsed = event_time - self._eval_last_time
            self._eval_area += self._eval_from_state() * elapsed
            self._imbalance_area += self._load_imbalance_from_state() * elapsed
            self._b4_area += self._b4_from_state() * elapsed
            self._eval_last_time = event_time

            if record.event_type == EventType.ARRIVAL and record.job_id is not None:
                job = self._jobs_by_id[record.job_id]
                self._eval_p = formulas.ema_update(
                    self._eval_p,
                    job.gpu_req,
                    self.cfg.workload.gpu_demands,
                    self.cfg.frag.alpha_ema,
                )
            elif (
                record.event_type in (EventType.ALLOCATE, EventType.COMPLETE)
                and record.cluster is not None
                and record.node is not None
                and record.gpu_free_after is not None
            ):
                self._eval_free[record.cluster][record.node] = record.gpu_free_after

            self._eval_processed_records += 1

        elapsed_to_now = max(0.0, current_time - self._eval_last_time)
        f_area_to_now = self._eval_area + self._eval_from_state() * elapsed_to_now
        imbalance_area_to_now = (
            self._imbalance_area
            + self._load_imbalance_from_state() * elapsed_to_now
        )
        b4_area_to_now = self._b4_area + self._b4_from_state() * elapsed_to_now
        if current_time <= 0:
            return (
                self._eval_from_state(),
                self._load_imbalance_from_state(),
                self._b4_from_state(),
            )
        return (
            f_area_to_now / current_time,
            imbalance_area_to_now / current_time,
            b4_area_to_now / current_time,
        )

    def _calculate_final_metrics(self):
        try:
            from ..experiments.run_marl import validation_metrics

            self.final_metrics = validation_metrics(
                self.jobs,
                self.event_log.records,
                self.cfg,
                self.current.sim_time,
            )
        except (RuntimeError, ValueError) as exc:
            self.final_metrics_error = str(exc)
