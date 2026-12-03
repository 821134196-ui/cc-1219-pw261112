"""Reclaim policies.

The engine hands each policy the *safe* candidate set (see `types.Candidate`):
resident, past minimum residency, and **not executing a batch**.  Extra
observed-history signals ride along on each candidate.  The policy returns one
victim; the engine removes it in a single place, so a policy can never evict a
running page even by accident.

AccessTime (``at``) -- baseline
    Least-recently-used, ties broken by least-served.  The natural serving
    default: reclaim whichever adaptor has been idle longest.  It sees nothing
    about how often a customer comes back or how much work an adaptor has done.

SwitchCost (``scs``) -- policy under test
    Reclaim the adaptor whose removal has the *lowest amortised switch cost*,
    estimated from observed history only:

        reuse(c) = served_requests / lifetime          (work per resident tick)
        score(c) = reuse(c) - switch_churn * recent_evictions(c)

    The victim is the candidate with the **highest** score.

    Why highest, not lowest: an adaptor is only a candidate while it is idle,
    i.e. at a burst boundary.  Evicting a hot adaptor then costs one page-in
    that is amortised over the next burst, which arrives immediately and is
    already queued; evicting a cold adaptor costs one page-in that serves a
    single sparse request and then sits idle again.  So the cheapest adaptor
    to lose is the one with the highest proven reuse rate, not the stalest one.
    The churn term stops the policy from repeatedly victimising the same
    adaptor, which is what makes a hot burst "always evict the low-frequency
    customer" under LRU.

    With ``switch_churn = 0`` the policy reduces to "evict the highest-reuse
    adaptor"; with no reuse signal at all (all adaptors freshly loaded, zero
    served) the final tie-break is least-recently-used, so SCS degrades to LRU
    on a cold start rather than doing something arbitrary.
"""

from __future__ import annotations

from typing import Protocol

from .types import Candidate, ServerConfig


class Policy(Protocol):
    name: str
    label: str

    def choose(self, candidates: list[Candidate], now: int, server) -> Candidate: ...


class AccessTime:
    """Least-recently-used baseline (ties by least-served, then name)."""

    name = "at"
    label = "access time (LRU)"

    def choose(self, candidates: list[Candidate], now: int, server) -> Candidate:
        if not candidates:
            raise ValueError("no candidates to choose from")
        return min(candidates, key=lambda c: (c.last_access, c.served_requests, c.customer))


class SwitchCost:
    """Churn-aware amortised-reuse eviction."""

    name = "scs"
    label = "switch cost"

    def __init__(self, config: ServerConfig):
        self.cfg = config

    def reuse(self, candidate: Candidate) -> float:
        return candidate.served_requests / max(1, candidate.lifetime)

    def score(self, candidate: Candidate) -> float:
        return self.reuse(candidate) - self.cfg.switch_churn * float(
            candidate.recent_evictions
        )

    def choose(self, candidates: list[Candidate], now: int, server) -> Candidate:
        if not candidates:
            raise ValueError("no candidates to choose from")
        # Highest score; ties prefer the stalest look, then the name, so the
        # result is deterministic and degrades to LRU when everything is tied.
        return max(
            candidates,
            key=lambda c: (self.score(c), -c.last_access, c.customer),
        )


def policy_for(name: str, config: ServerConfig) -> Policy:
    if name == "at":
        return AccessTime()
    if name == "scs":
        return SwitchCost(config)
    raise ValueError(f"unknown policy {name!r}; expected one of {POLICY_NAMES}")


POLICY_NAMES = ("at", "scs")
POLICY_LABELS = {"at": AccessTime.label, "scs": SwitchCost.label}
