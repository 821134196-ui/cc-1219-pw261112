"""Adaptive-adapter serving prototype.

The public surface is deliberately small: build a `Request` trace, pick a
`ServerConfig` and a policy name (``"at"`` or ``"scs"``), and call `run`.
"""

from .engine import AdapterServer, PlacementError, load_will_fail
from .model import AffineModel
from .policies import POLICY_LABELS, POLICY_NAMES, policy_for
from .run import Report, run, run_both
from .types import (
    AdapterState,
    Batch,
    Candidate,
    Completion,
    CustomerStats,
    Eviction,
    LoadFailure,
    LoadState,
    Request,
    ServerConfig,
)
from .workload import CustomerProfile, Workload, build_workload

__all__ = [
    "AdapterServer",
    "PlacementError",
    "load_will_fail",
    "AffineModel",
    "POLICY_LABELS",
    "POLICY_NAMES",
    "policy_for",
    "Report",
    "run",
    "run_both",
    "Request",
    "ServerConfig",
    "AdapterState",
    "Batch",
    "Candidate",
    "Completion",
    "CustomerStats",
    "Eviction",
    "LoadFailure",
    "LoadState",
    "CustomerProfile",
    "Workload",
    "build_workload",
]
