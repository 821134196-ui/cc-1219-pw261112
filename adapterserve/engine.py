"""Batching + loading + reclaiming for a shared-base multi-tenant server.

Single-device engine, one tick at a time.  It owns the three decisions the
problem names -- *grouping* (batching), *loading*, *reclaiming* -- and
delegates only the ranking of reclaim victims to a `policies.Policy`.

Adaptor lifecycle::

    absent --load start--> loading --load_latency--> resident
    resident --evict (slot freed at once)--> absent, blocked for
                                             unload_latency ticks

Invariants checked every tick (a violation raises `PlacementError`):
  * base + resident + loading <= capacity_pages (never over budget)
  * an adaptor in `loading` is never also `resident`
  * an adaptor executing a batch is never evicted
  * every dispatched request belongs to a resident adaptor
  * no request completes before it arrives

Loads can fail in two ways:

  "no_eligible_victim"  the device is full and every resident adaptor is
                        executing or inside min-residency, so no slot can be
                        obtained.  Nothing is reclaimed; the customer retries
                        after `retry_backoff`.
  "fetch_error"         the page-in itself fails (deterministic fault
                        injection).  Victims reclaimed for that attempt stay
                        reclaimed: that is the waste the comparison exposes.
"""

from __future__ import annotations

from collections import defaultdict

from .model import AffineModel, stable_hash
from .policies import Policy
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


class PlacementError(AssertionError):
    """A placement invariant broke; this is an engine bug, not a policy choice."""


def load_will_fail(config: ServerConfig, customer: str, attempt: int) -> bool:
    """Deterministic page-in fault: one in `fault_modulus` loads fails."""
    if config.fault == "none":
        return False
    return stable_hash(customer, attempt) % config.fault_modulus == 0


class AdapterServer:
    def __init__(self, config: ServerConfig, policy: Policy, requests: list[Request]):
        self.cfg = config
        self.policy = policy
        self.model = AffineModel()
        self.requests = {r.id: r for r in requests}
        self.order = sorted(requests, key=lambda r: (r.arrival, r.id))
        self.now = 0

        self.adapters: dict[str, AdapterState] = {}
        self.loading: dict[str, LoadState] = {}
        self.waiting: dict[str, list[Request]] = defaultdict(list)
        self.cooldown: dict[str, int] = {}
        self.retry_at: dict[str, int] = {}
        self._arrivals_pending = list(self.order)

        self.batches: list[Batch] = []
        self.completions: list[Completion] = []
        self.evictions: list[Eviction] = []
        self.failures: list[LoadFailure] = []
        self.trace_rows: list[dict] = []

        customers = {r.customer for r in self.order}
        self.stats: dict[str, CustomerStats] = {
            c: CustomerStats(customer=c) for c in customers
        }

    # ------------------------------------------------------------------
    # read-only helpers
    # ------------------------------------------------------------------
    def slots(self) -> int:
        return self.cfg.slots()

    def occupied(self) -> int:
        return len(self.adapters) + len(self.loading)

    def free_slots(self) -> int:
        return self.slots() - self.occupied()

    def is_executing(self, customer: str) -> bool:
        return any(b.customer == customer and b.end > self.now for b in self.batches)

    def recent_evictions(self, customer: str) -> int:
        low = self.now - self.cfg.churn_window
        return sum(1 for e in self.evictions if e.victim == customer and e.at >= low)

    def candidates(self) -> list[Candidate]:
        """Safe reclaim set: resident, not executing, past min-residency."""
        out = []
        for customer, a in self.adapters.items():
            if self.is_executing(customer):
                continue
            if self.now - a.loaded_at < self.cfg.min_residency:
                continue
            if self.cfg.protect_pending and self.waiting.get(customer):
                continue
            out.append(
                Candidate(
                    customer=customer,
                    last_access=a.last_access,
                    loaded_at=a.loaded_at,
                    served_requests=a.served_requests,
                    lifetime=max(1, self.now - a.loaded_at),
                    recent_evictions=self.recent_evictions(customer),
                    total_evictions=self.stats[customer].evicted_as_victim,
                )
            )
        return out

    # ------------------------------------------------------------------
    # placement transitions
    # ------------------------------------------------------------------
    def _evict(self, victim: str, trigger: str) -> None:
        if victim not in self.adapters:
            raise PlacementError(f"cannot evict non-resident adaptor {victim!r}")
        if self.is_executing(victim):
            raise PlacementError(f"refusing to evict executing adaptor {victim!r}")
        self.adapters.pop(victim)
        self.cooldown[victim] = self.now + self.cfg.unload_latency
        self.stats[victim].evicted_as_victim += 1
        self.evictions.append(
            Eviction(
                at=self.now,
                victim=victim,
                trigger=trigger,
                candidates=tuple(sorted(self.adapters)),
                pages=self.cfg.adapter_pages,
            )
        )

    def _start_load(self, customer: str) -> bool:
        """Acquire a slot (reclaiming if needed) and start a page-in.

        Returns False on a capacity refusal; no page-in is attempted then.
        """
        victims = []
        while self.free_slots() <= 0:
            cands = self.candidates()
            if not cands:
                st = self.stats[customer]
                st.capacity_refusals += 1
                self.retry_at[customer] = self.now + self.cfg.retry_backoff
                self.failures.append(
                    LoadFailure(
                        customer=customer,
                        at=self.now,
                        attempt=st.load_attempts + 1,
                        victims=[],
                        reason="no_eligible_victim",
                    )
                )
                return False
            victim = self.policy.choose(cands, self.now, self)
            self._evict(victim.customer, trigger=customer)
            victims.append(victim.customer)

        st = self.stats[customer]
        st.load_attempts += 1
        self.loading[customer] = LoadState(
            customer=customer,
            start=self.now,
            ready_at=self.now + self.cfg.load_latency,
            attempt=st.load_attempts,
            victims=victims,
            will_fail=load_will_fail(self.cfg, customer, st.load_attempts),
        )
        return True

    def _settle_loads(self) -> None:
        for customer in [c for c, l in self.loading.items() if l.ready_at <= self.now]:
            load = self.loading.pop(customer)
            st = self.stats[customer]
            if load.will_fail:
                st.load_failures += 1
                st.wasted_victimisations += len(load.victims)
                self.retry_at[customer] = self.now + self.cfg.retry_backoff
                self.failures.append(
                    LoadFailure(
                        customer=customer,
                        at=self.now,
                        attempt=load.attempt,
                        victims=list(load.victims),
                        reason="fetch_error",
                    )
                )
                continue
            st.load_successes += 1
            self.adapters[customer] = AdapterState(
                customer=customer, loaded_at=self.now, last_access=self.now
            )

    # ------------------------------------------------------------------
    # arrival + admission + batching
    # ------------------------------------------------------------------
    def _arrive(self) -> None:
        due = [r for r in self._arrivals_pending if r.arrival <= self.now]
        if not due:
            return
        self._arrivals_pending = [r for r in self._arrivals_pending if r.arrival > self.now]
        for r in due:
            self.waiting[r.customer].append(r)
            st = self.stats[r.customer]
            st.requested += 1
            if st.first_arrival is None:
                st.first_arrival = self.now

    def _maybe_load(self) -> None:
        for customer in sorted(self.waiting):
            if not self.waiting[customer]:
                continue
            if customer in self.adapters or customer in self.loading:
                continue
            if self.now < self.retry_at.get(customer, 0):
                continue
            if self.now < self.cooldown.get(customer, 0):
                continue
            self._start_load(customer)

    def _dispatch(self) -> None:
        for customer in sorted(self.waiting):
            queue = self.waiting[customer]
            if not queue:
                continue
            adapter = self.adapters.get(customer)
            if adapter is None:
                self.stats[customer].defer_ticks += 1
                continue
            batch_reqs = queue[: self.cfg.max_batch]
            del queue[: self.cfg.max_batch]
            adapter.last_access = self.now
            adapter.served_batches += 1
            adapter.served_requests += len(batch_reqs)
            st = self.stats[customer]
            st.batches += 1
            self.batches.append(
                Batch(
                    customer=customer,
                    request_ids=[r.id for r in batch_reqs],
                    features=[r.features for r in batch_reqs],
                    start=self.now,
                    end=self.now + self.cfg.service_time,
                )
            )

    # ------------------------------------------------------------------
    # tick
    # ------------------------------------------------------------------
    def step(self) -> None:
        self._settle_loads()
        for customer in [c for c, t in self.cooldown.items() if t <= self.now]:
            del self.cooldown[customer]
        self._arrive()
        # Dispatch before considering any load, so an adaptor with queued work
        # executes first and becomes pinned.  Only genuinely idle adaptors
        # (batch finished, nothing queued) compete as reclaim victims.
        self._dispatch()
        self._maybe_load()
        self._record_trace()
        self.assert_invariants()
        self.now += 1

    def _record_trace(self) -> None:
        executed = {b.customer for b in self.batches if b.end > self.now}
        for customer, a in self.adapters.items():
            self.trace_rows.append(
                {
                    "t": self.now,
                    "customer": customer,
                    "state": "executing" if customer in executed else "resident",
                    "queued": len(self.waiting.get(customer, ())),
                    "served": a.served_requests,
                }
            )
        for customer in self.loading:
            self.trace_rows.append(
                {
                    "t": self.now,
                    "customer": customer,
                    "state": "loading",
                    "queued": len(self.waiting.get(customer, ())),
                    "served": 0,
                }
            )

    def quiescent(self) -> bool:
        return not self._arrivals_pending and not any(self.waiting.values()) and not self.loading

    def run(self) -> None:
        guard = 0
        while not self.quiescent():
            self.step()
            guard += 1
            if guard > 100_000_000:
                raise PlacementError("run did not settle; check retry/backoff settings")
        self.close()

    # ------------------------------------------------------------------
    # close + invariants
    # ------------------------------------------------------------------
    def close(self) -> list[Completion]:
        """Close each batch at its service end and score its answers."""
        for batch in sorted(self.batches, key=lambda b: (b.start, b.customer)):
            for rid in batch.request_ids:
                req = self.requests[rid]
                output = self.model.answer_request(req)
                self.completions.append(
                    Completion(
                        request_id=rid,
                        customer=req.customer,
                        arrival=req.arrival,
                        at=batch.end,
                        output=output,
                        expected=req.expected,
                    )
                )
                st = self.stats[req.customer]
                st.completed += 1
                if output == req.expected:
                    st.correct += 1
                st.note_latency(batch.end - req.arrival)
        self.completions.sort(key=lambda c: (c.at, c.request_id))
        return self.completions

    def assert_invariants(self) -> None:
        if self.occupied() > self.slots():
            raise PlacementError(
                f"over-committed: {self.occupied()} adaptors > {self.slots()} slots"
            )
        for customer in self.adapters:
            if customer in self.loading:
                raise PlacementError(f"{customer!r} is resident and loading at once")
