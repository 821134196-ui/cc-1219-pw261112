# adapterserve

A runnable simulation of multi-tenant serving on one device with **shared
base weights** plus one small **customer adaptor** per tenant.  The device
cannot hold every adaptor at once, an adaptor that is currently executing a
page cannot be reclaimed, and a bursty stream must not keep pushing a
low-frequency customer's adaptor out of memory.

The prototype implements group-batching, loading, and reclamation end to end
on a real request trace, then compares two reclaim policies:

* **`at`** — access-time baseline (least-recently-used);
* **`scs`** — switch-cost (amortised-reuse, churn-aware).

It checks every customer's answers independently and reports replacement
counts per customer, under both clean and fault-injected loads.

## Model

* One device with `capacity_pages` pages.  The shared base model is
  `base_pages` and always resident.  Each customer adaptor is
  `adapter_pages`; the number of adaptor slots is derived:
  `slots = (capacity - base) // adapter`.
* Requests are `(id, customer, arrival, features, expected)`.  `expected`
  is computed offline from a fixed integer surrogate (base weights + that
  customer's adaptor weights), so the server's answer can be checked per
  request and per customer without trusting its own counters.
* Adaptor lifecycle:
  `absent → loading (load_latency) → resident → evicted (slot free at once,
  customer cools down for unload_latency) → absent`.
* Each tick: settle loads → dispatch ready work (this pins an executing
  adaptor) → start loads for customers whose adaptor is absent → record.
* Loads can fail:
  * `fetch_error` — the page-in is aborted after victims were reclaimed; the
    reclaimed pages are counted as **waste** and the customer backs off;
  * `no_eligible_victim` — the device is full of executing / minimum-residency
    adaptors, so no slot can be obtained; nothing is reclaimed.

The engine asserts after every tick that
`resident + loading + settling ≤ slots`, that an adaptor is in at most one
state, and that an executing adaptor is never evicted.  A violation raises
`PlacementError` rather than producing a silently wrong run.

## Policies

Both are handed a *safe* candidate set: resident, past minimum residency, and
not executing.  The engine removes the chosen victim; a policy can never
touch placement itself.

`at` (baseline) evicts the least-recently-used candidate, ties by
least-served.

`scs` (under test) scores each candidate by

```
score = served_requests / lifetime  −  switch_churn × recent_evictions
```

and evicts the **highest** score.  The intuition: a candidate is only idle
at a burst boundary.  Losing a hot adaptor costs one page-in that is
amortised over the next burst, which is already queued; losing a cold
adaptor costs a page-in for a single sparse request and then sits idle
again.  The churn term stops the same adaptor being victimised repeatedly —
which is exactly the failure mode of LRU here (every burst makes the idle
cold adaptor look stalest).  With no reuse signal and no churn, `scs`
degrades to LRU via its tie-break.

## Run it

```bash
python3 -m adapterserve.demo            # side-by-side tables
python3 -m adapterserve.demo --fault    # inject page-in failures
python3 -m adapterserve.demo --json     # JSON report
python3 -m unittest discover -s tests   # test suite
```

No third-party dependencies; Python 3.10+.

## Measured comparison (default demo workload)

Workload: 2 hot customers (10 bursts × 4 requests), 3 cold customers (one
request every 12 ticks over 100 ticks), 1 one-shot; 104 requests.  Device:
5 pages = 1 shared base + 4 adaptor slots; load latency 2, unload latency 1,
service time 2, max batch 4.

| metric (whole run)      | `at` (LRU) | `scs` | delta |
|-------------------------|-----------:|------:|------:|
| total replacements      |         35 |    23 |   −12 |
| cold-customer page-ins  |         20 |    13 |    −7 |
| hot-customer page-ins   |         14 |     9 |    −5 |
| cold adaptors evicted   |         18 |    11 |    −7 |
| load failures           |          0 |     0 |     0 |
| all answers correct     |        yes |   yes |     — |

With page-in faults enabled (`--fault`), both policies still answer every
request correctly; `scs` cuts total replacements 40 → 32 and cold
replacements 24 → 17, while both see 7 injectable failures.

Per-customer replacement counts move in the intended direction: under LRU
each cold customer is reloaded 6–7 times; under `scs`, 4–5 times.

## What is and is not modelled

* Not a real GPU or an autotuned LLM.  The surrogate is integer arithmetic
  chosen to make misplacement *observable*, not to predict latency.
* Memory is a page budget; there is no allocator fragmentation beyond the
  whole pages the config declares.
* Load failures are deterministic fault injection, not device error codes.
* Admission is one pass per tick; there is no multi-step global planner, so
  a policy that wants to protect an adaptor has to do it by choosing a
  different victim (or by the engine's `min_residency` / `retry_backoff`
  knobs), not by reserving slots for the future.
