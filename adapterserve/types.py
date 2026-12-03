"""Shared records for the adapter-serving simulator.

Memory is measured in **pages**.  The device holds ``capacity_pages`` pages;
the shared base model occupies ``base_pages`` pages and stays resident for the
whole run; each customer's adaptor occupies ``adapter_pages`` pages.  The
number of adaptor slots is therefore derived:

    slots = (capacity_pages - base_pages) // adapter_pages

Times are integer ticks on one clock.  Runs are deterministic: the same
request trace with the same policy always yields the same report.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    """A runnable inference request and the answer it must produce.

    ``features`` is the payload; ``expected`` is the output of the shared base
    model plus this customer's adaptor, computed offline.  The server
    recomputes that value when the request executes, so every customer's
    results can be checked independently of the scheduler's bookkeeping.
    """

    id: int
    customer: str
    arrival: int
    features: tuple[int, ...]
    expected: int
    adapter_version: int = 0

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("request id must be non-negative")
        if self.arrival < 0:
            raise ValueError("arrival must be non-negative")
        if not self.features:
            raise ValueError("features must not be empty")
        if self.adapter_version < 0:
            raise ValueError("adapter_version must be non-negative")


@dataclass(frozen=True)
class ServerConfig:
    """Device layout and scheduling knobs, all in integer pages / ticks.

    base_pages       pages of shared foundation weights; always resident
    capacity_pages   whole device, base included
    adapter_pages    pages each customer adaptor needs
    load_latency     ticks a page-in takes before the adaptor is usable
    unload_latency   ticks after eviction before the customer may reload
    service_time     ticks a dispatched batch occupies its adaptor
    max_batch        most requests of one customer executed in one batch
    min_residency    ticks an adaptor must stay before it is reclaimable
    retry_backoff    ticks a customer waits after a failed load
    churn_window     ticks of victimisation history counted as recent churn
    protect_pending  engine guard: never reclaim an adaptor with queued demand
    fault            load-failure source: "none" or "deadbeef"
    fault_modulus    one in `fault_modulus` page-ins fails when faults are on
    switch_churn     churn weight of the switch-cost policy
    """

    base_pages: int = 1
    capacity_pages: int = 5
    adapter_pages: int = 1
    load_latency: int = 2
    unload_latency: int = 1
    service_time: int = 2
    max_batch: int = 4
    min_residency: int = 0
    retry_backoff: int = 1
    churn_window: int = 32
    protect_pending: bool = False
    fault: str = "none"
    fault_modulus: int = 7
    switch_churn: float = 1.0

    def __post_init__(self) -> None:
        if self.base_pages <= 0:
            raise ValueError("base_pages must be positive")
        if self.capacity_pages <= self.base_pages:
            raise ValueError("capacity must leave room beside the base weights")
        if self.adapter_pages <= 0:
            raise ValueError("adapter_pages must be positive")
        if self.slots() <= 0:
            raise ValueError("no whole adaptor fits beside the base weights")
        if self.load_latency < 1:
            raise ValueError("load_latency must be at least 1 tick")
        if self.unload_latency < 0:
            raise ValueError("unload_latency must be non-negative")
        if self.service_time < 1:
            raise ValueError("service_time must be at least 1 tick")
        if self.max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        if self.min_residency < 0:
            raise ValueError("min_residency must be non-negative")
        if self.retry_backoff < 1:
            raise ValueError("retry_backoff must be at least 1 tick")
        if self.churn_window < 0:
            raise ValueError("churn_window must be non-negative")
        if self.fault not in ("none", "deadbeef"):
            raise ValueError(f"unknown load-failure source {self.fault!r}")
        if self.fault_modulus < 1:
            raise ValueError("fault_modulus must be at least 1")
        if self.switch_churn < 0:
            raise ValueError("switch_churn must be non-negative")

    def slots(self) -> int:
        """Adaptor slots that fit beside the always-resident base weights."""
        return (self.capacity_pages - self.base_pages) // self.adapter_pages

    def spare_pages(self) -> int:
        return self.capacity_pages - (self.base_pages + self.slots() * self.adapter_pages)

    def describe(self) -> str:
        return (
            f"device={self.capacity_pages}p (base {self.base_pages}p + "
            f"{self.slots()} adaptor slots x {self.adapter_pages}p, "
            f"{self.spare_pages()}p spare); load={self.load_latency}, "
            f"unload={self.unload_latency}, service={self.service_time}, "
            f"max_batch={self.max_batch}"
        )


@dataclass(frozen=True)
class Candidate:
    """A resident adaptor and the read-only signals a policy may rank it by.

    The engine builds this set after removing executing adaptors and adaptors
    inside their minimum residency, so every candidate is *safe* to reclaim.
    Everything here is observed history: no future knowledge is encoded.
    """

    customer: str
    last_access: int
    loaded_at: int
    served_requests: int  # requests served by this adaptor since this load
    lifetime: int  # ticks this adaptor has been resident
    recent_evictions: int  # victimisations inside churn_window
    total_evictions: int


@dataclass
class AdapterState:
    customer: str
    loaded_at: int
    last_access: int
    served_batches: int = 0
    served_requests: int = 0


@dataclass
class LoadState:
    """An asynchronous page-in; it reserves its slot the moment it starts."""

    customer: str
    start: int
    ready_at: int
    attempt: int
    victims: list[str] = field(default_factory=list)
    will_fail: bool = False


@dataclass
class Batch:
    customer: str
    request_ids: list[int]
    features: list[tuple[int, ...]]
    start: int
    end: int
    outputs: list[int] = field(default_factory=list)


@dataclass
class Completion:
    request_id: int
    customer: str
    arrival: int
    at: int
    output: int
    expected: int

    @property
    def correct(self) -> bool:
        return self.output == self.expected


@dataclass
class LoadFailure:
    """A load attempt that did not produce a resident adaptor.

    "fetch_error"         the page-in aborted after victims were reclaimed, so
                          those reclaims were wasted.
    "no_eligible_victim"  the device was full of adaptors that could not be
                          reclaimed (executing or inside min-residency); no
                          reclaim was attempted.
    """

    customer: str
    at: int
    attempt: int
    victims: list[str]
    reason: str

    @property
    def wasted_victims(self) -> int:
        return len(self.victims) if self.reason == "fetch_error" else 0


@dataclass
class Eviction:
    at: int
    victim: str
    trigger: str
    candidates: tuple[str, ...]
    pages: int


@dataclass
class CustomerStats:
    customer: str
    kind: str = "unknown"
    first_arrival: int | None = None
    requested: int = 0
    completed: int = 0
    correct: int = 0
    batches: int = 0
    load_attempts: int = 0  # page-ins started, successful or failed
    load_successes: int = 0
    load_failures: int = 0  # page-in fetch errors
    capacity_refusals: int = 0  # loads never started: no eligible victim
    evicted_as_victim: int = 0
    wasted_victimisations: int = 0
    defer_ticks: int = 0
    latency_sum: int = 0
    latency_max: int = 0

    @property
    def missing(self) -> int:
        return self.requested - self.completed

    @property
    def all_correct(self) -> bool:
        return self.missing == 0 and self.correct == self.completed

    @property
    def latency_avg(self) -> float:
        return 0.0 if self.completed == 0 else self.latency_sum / self.completed

    def note_latency(self, ticks: int) -> None:
        self.latency_sum += ticks
        self.latency_max = max(self.latency_max, ticks)
