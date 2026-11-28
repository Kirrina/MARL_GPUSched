"""Enum dung chung. Gia tri la str de JSON-serialize truc tiep."""
from enum import Enum


class DecisionType(str, Enum):
    MANAGEMENT = "management"
    CLUSTER = "cluster"


class ActionType(str, Enum):
    SELECT_CLUSTER = "select_cluster"
    FORWARD = "forward"
    ALLOCATE = "allocate"


class PlacementStatus(str, Enum):
    OK = "ok"
    INVALID = "invalid"  # action sai mask; simulator KHONG doi trang thai


class JobStatus(str, Enum):
    WAITING = "waiting"
    SCHEDULING = "scheduling"
    RUNNING = "running"
    COMPLETED = "completed"
    UNSCHEDULABLE = "unschedulable"


class EventType(str, Enum):
    ARRIVAL = "arrival"
    DEFER = "defer"
    PRIORITY_LOCK_ON = "priority_lock_on"
    PRIORITY_LOCK_OFF = "priority_lock_off"
    UNSCHEDULABLE = "unschedulable"
    SELECT_CLUSTER = "select_cluster"
    FORWARD = "forward"
    ALLOCATE = "allocate"
    COMPLETE = "complete"


class WorkloadSource(str, Enum):
    SYNTHETIC = "synthetic"
    PHILLY = "philly"
    SYNTHETIC_FILL = "synthetic_fill"  # D4: job bo sung khi Philly sau loc khong du


class PolicyId(str, Enum):
    MANAGEMENT = "management"
    CLUSTER_SHARED = "cluster_shared"
