"""Deterministic surrogate for "shared base weights + per-customer adaptor".

Not a neural network: a stand-in whose only job is to make the serving
problem *verifiable*.  Every request carries the answer it must get, the
server recomputes that answer when the request actually executes, and a
completion counts as correct only if the two agree.  A misplaced batch, a
request served under another customer's adaptor, a dropped or duplicated
request all show up as a wrong or missing answer.

    output = (sum_i features[i] * (base[i] + adaptor[i])) mod P

The base vector is shared and resident for the whole run; the adaptor vector
is a pure function of the customer name and adaptor version, so it survives
eviction and reload unchanged.
"""

from __future__ import annotations

from .types import Request

DIM = 6
MOD = 1_000_003


def stable_hash(text: str, salt: int = 0) -> int:
    """Portable string hash (built-in hash() is salted per process)."""
    acc = salt
    for i, ch in enumerate(text):
        acc = (acc * 131 + ord(ch) + 7 * i) % MOD
    return acc


class AffineModel:
    def __init__(self, seed: int = 7, dim: int = DIM):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.seed = seed
        self.dim = dim

    def base(self) -> tuple[int, ...]:
        return tuple((self.seed * 31 + i * 97) % 41 for i in range(self.dim))

    def adaptor(self, customer: str, version: int = 0) -> tuple[int, ...]:
        h = stable_hash(customer, self.seed + 13 * version)
        return tuple((h + 7 * i) % 53 for i in range(self.dim))

    def weights(self, customer: str, version: int = 0) -> tuple[int, ...]:
        return tuple(b + a for b, a in zip(self.base(), self.adaptor(customer, version)))

    def answer(self, customer: str, features: tuple[int, ...], version: int = 0) -> int:
        if len(features) != self.dim:
            raise ValueError(f"expected {self.dim} features, got {len(features)}")
        return sum(f * w for f, w in zip(features, self.weights(customer, version))) % MOD

    def answer_request(self, request: Request) -> int:
        return self.answer(request.customer, request.features, request.adapter_version)
