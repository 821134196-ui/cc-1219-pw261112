"""Synthetic request traces: hot bursty streams plus cold customers.

The workload puts the *device* under pressure while keeping every customer's
answers independently checkable:

* **hot** customers send dense bursts (several requests back to back, bursts
  a few ticks apart).  With more hot customers than adaptor slots, bursts
  contend for slots and the scheduler must reclaim.
* **cold** customers send one request per visit at long, irregular intervals.
  These are exactly the customers LRU reclaims at every burst and then pays a
  page-in for on every visit.
* **oneshot** customers appear once; they exercise load failures when no slot
  can be obtained and are never supposed to stay resident.

Every request's `expected` answer is computed here, before anything is
scheduled, so a checker can verify all results without trusting the server.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .model import DIM, AffineModel
from .types import Request


@dataclass(frozen=True)
class CustomerProfile:
    name: str
    kind: str  # "hot" | "cold" | "oneshot"
    burst: int
    gap: int


@dataclass
class Workload:
    name: str
    requests: list[Request]
    profiles: dict[str, CustomerProfile]
    model_seed: int = 7

    @property
    def kinds(self) -> dict[str, str]:
        return {name: p.kind for name, p in self.profiles.items()}

    def by_customer(self) -> dict[str, list[Request]]:
        out: dict[str, list[Request]] = {}
        for r in self.requests:
            out.setdefault(r.customer, []).append(r)
        return out

    def check(self, completions: dict[int, object]) -> list[str]:
        """Problem descriptions for missing or wrong answers (empty = all good)."""
        problems = []
        for r in self.requests:
            done = completions.get(r.id)
            if done is None:
                problems.append(f"missing request {r.id} ({r.customer}@{r.arrival})")
            elif getattr(done, "output", None) != r.expected:
                problems.append(
                    f"wrong answer for request {r.id} ({r.customer}@{r.arrival}): "
                    f"got {getattr(done, 'output', None)}, want {r.expected}"
                )
        return problems

    def verify_customers(self, completions: dict[int, object]) -> dict[str, list[str]]:
        """Per-customer problem list; an empty list means the customer is correct."""
        out: dict[str, list[str]] = {c: [] for c in self.profiles}
        for r in self.requests:
            done = completions.get(r.id)
            if done is None:
                out[r.customer].append(f"missing {r.id}")
            elif getattr(done, "output", None) != r.expected:
                out[r.customer].append(f"wrong {r.id}")
        return out


def build_workload(
    *,
    hot: int = 2,
    cold: int = 3,
    oneshot: int = 1,
    seed: int = 7,
    burst: int = 4,
    burst_stride: int = 8,
    hot_cycles: int = 10,
    cold_every: int = 9,
    cold_span: int = 80,
    oneshot_at: tuple[int, ...] | None = None,
    model_seed: int = 7,
    dim: int = DIM,
    name: str | None = None,
) -> Workload:
    """Build a deterministic mixed hot/cold trace.

    Hot customer ``i`` runs ``hot_cycles`` bursts of ``burst`` requests;
    burst ``k`` starts at ``k * (burst + burst_stride) + i``.  Cold customer
    ``i`` sends one request every ``cold_every`` ticks starting at ``7 + 5*i``.
    One-shot customer ``i`` sends a single request at ``oneshot_at[i]``
    (default: mid-run).

    Ids are assigned after sorting by arrival, so they are dense and stable.
    """
    if min(hot, cold, oneshot) < 0:
        raise ValueError("customer counts must be non-negative")
    if burst < 1 or hot_cycles < 1:
        raise ValueError("burst and hot_cycles must be at least 1")
    rng = random.Random(seed)
    model = AffineModel(model_seed, dim)
    raw: list[tuple[int, str, tuple[int, ...], int]] = []
    profiles: dict[str, CustomerProfile] = {}

    def emit(customer: str, arrival: int) -> None:
        feats = tuple(rng.randint(1, 9) for _ in range(dim))
        raw.append((arrival, customer, feats, model.answer(customer, feats)))

    cycle = burst + burst_stride
    for i in range(hot):
        c = f"hot{i}"
        profiles[c] = CustomerProfile(c, "hot", burst, cycle)
        for k in range(hot_cycles):
            for j in range(burst):
                emit(c, k * cycle + i + j)

    for i in range(cold):
        c = f"cold{i}"
        profiles[c] = CustomerProfile(c, "cold", 1, cold_every)
        t = 7 + 5 * i
        while t < cold_span:
            emit(c, t)
            t += cold_every

    if oneshot_at is None:
        mid = (hot_cycles * cycle) // 2
        oneshot_at = tuple(mid + 3 * i for i in range(oneshot))
    for i in range(oneshot):
        c = f"oneshot{i}"
        profiles[c] = CustomerProfile(c, "oneshot", 1, 10**9)
        emit(c, oneshot_at[i] if i < len(oneshot_at) else 40 + i)

    raw.sort(key=lambda item: (item[0], item[1], item[2]))
    requests = [
        Request(id=idx, customer=c, arrival=t, features=f, expected=e)
        for idx, (t, c, f, e) in enumerate(raw)
    ]
    return Workload(
        name=name or f"mixed-{hot}h-{cold}c-{oneshot}o",
        requests=requests,
        profiles=profiles,
        model_seed=model_seed,
    )
