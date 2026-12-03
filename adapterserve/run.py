"""Run harness: drive the engine, collect a comparable report per policy.

One `run` owns one policy name, one trace, one config.  It returns a `Report`
with everything the comparison needs:

  * a per-customer result table (requested / completed / correct / missing),
  * per-customer replacements (page-ins attempted) and victimisations,
  * total replacements, load failures, capacity refusals and evictions,
  * the per-customer verdict from `workload.verify_customers`, derived from
    the trace alone and independent of the engine's own counters,
  * `finished`, which is true only if the run ended quiescent.

`Report.digest()` is a string a scaled-clock replay must reproduce.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .engine import AdapterServer, PlacementError
from .policies import POLICY_LABELS, policy_for
from .types import CustomerStats, ServerConfig
from .workload import Workload


@dataclass
class CustomerRow:
    customer: str
    kind: str
    requested: int
    completed: int
    correct: int
    missing: int
    replacements: int
    load_failures: int
    capacity_refusals: int
    evicted_as_victim: int
    wasted_victimisations: int
    latency_avg: float
    latency_max: int
    ok: bool
    problems: list[str] = field(default_factory=list)


@dataclass
class Report:
    policy: str
    policy_label: str
    workload: str
    config: str
    slots: int
    customers: list[CustomerRow]
    total_requests: int
    total_completed: int
    total_correct: int
    total_replacements: int
    total_load_failures: int
    total_capacity_refusals: int
    total_evictions: int
    total_wasted_victimisations: int
    makespan: int
    finished: bool
    ok: bool
    digest: str
    errors: list[str] = field(default_factory=list)

    def by_customer(self) -> dict[str, CustomerRow]:
        return {row.customer: row for row in self.customers}

    def cold_replacements(self) -> int:
        return sum(r.replacements for r in self.customers if r.kind == "cold")

    def hot_replacements(self) -> int:
        return sum(r.replacements for r in self.customers if r.kind == "hot")

    def cold_evictions(self) -> int:
        return sum(r.evicted_as_victim for r in self.customers if r.kind == "cold")

    def as_dict(self) -> dict:
        return asdict(self)

    def summary_line(self) -> str:
        return (
            f"{self.policy:<3} ok={self.ok} "
            f"done={self.total_completed}/{self.total_requests} "
            f"correct={self.total_correct} "
            f"replacements={self.total_replacements} "
            f"failures={self.total_load_failures} "
            f"refusals={self.total_capacity_refusals} "
            f"evictions={self.total_evictions}"
        )


def _customer_row(stats: CustomerStats, kind: str, problems: list[str]) -> CustomerRow:
    return CustomerRow(
        customer=stats.customer,
        kind=kind,
        requested=stats.requested,
        completed=stats.completed,
        correct=stats.correct,
        missing=stats.missing,
        replacements=stats.load_attempts,
        load_failures=stats.load_failures,
        capacity_refusals=stats.capacity_refusals,
        evicted_as_victim=stats.evicted_as_victim,
        wasted_victimisations=stats.wasted_victimisations,
        latency_avg=round(stats.latency_avg, 2),
        latency_max=stats.latency_max,
        ok=not problems,
        problems=problems,
    )


def _digest(server: AdapterServer) -> str:
    """Order-stable fingerprint of every decision the scheduler made."""
    parts = [f"E{e.at}:{e.victim}<-{e.trigger}" for e in server.evictions]
    parts += [f"F{f.at}:{f.customer}:{f.reason}:{','.join(f.victims)}" for f in server.failures]
    parts += [f"C{c.at}:{c.request_id}:{c.output}" for c in server.completions]
    return "|".join(parts)


def run(workload: Workload, config: ServerConfig, policy: str) -> tuple[AdapterServer, Report]:
    """Execute one policy over one trace.  Returns the live server and report."""
    server = AdapterServer(config, policy_for(policy, config), workload.requests)
    for customer, kind in workload.kinds.items():
        server.stats[customer].kind = kind
    try:
        server.run()
    except PlacementError as exc:
        return server, _report(server, workload, config, policy, error=str(exc))
    return server, _report(server, workload, config, policy)


def _report(server, workload, config, policy, error: str | None = None) -> Report:
    completions = {c.request_id: c for c in server.completions}
    problems = workload.verify_customers(completions)
    rows = [
        _customer_row(server.stats[c], workload.kinds.get(c, "unknown"), problems[c])
        for c in sorted(workload.profiles)
    ]
    finished = server.quiescent()
    all_correct = not any(problems.values())
    return Report(
        policy=policy,
        policy_label=POLICY_LABELS[policy],
        workload=workload.name,
        config=config.describe(),
        slots=config.slots(),
        customers=rows,
        total_requests=sum(s.requested for s in server.stats.values()),
        total_completed=sum(s.completed for s in server.stats.values()),
        total_correct=sum(s.correct for s in server.stats.values()),
        total_replacements=sum(s.load_attempts for s in server.stats.values()),
        total_load_failures=sum(s.load_failures for s in server.stats.values()),
        total_capacity_refusals=sum(s.capacity_refusals for s in server.stats.values()),
        total_evictions=len(server.evictions),
        total_wasted_victimisations=sum(s.wasted_victimisations for s in server.stats.values()),
        makespan=max((c.at for c in server.completions), default=0),
        finished=finished,
        ok=finished and all_correct,
        digest=_digest(server),
        errors=[error] if error else [],
    )


def run_both(workload: Workload, config: ServerConfig) -> dict[str, Report]:
    """Run the baseline and the switch-cost policy on identical inputs."""
    return {name: run(workload, config, name)[1] for name in ("at", "scs")}
