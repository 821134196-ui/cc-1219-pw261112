"""Side-by-side comparison of access-time and switch-cost reclaim.

Run:  python3 -m adapterserve.demo            (human-readable tables)
      python3 -m adapterserve.demo --json     (machine-readable report)
      python3 -m adapterserve.demo --fault    (inject page-in load failures)

The demo is deliberately small: two hot customers, three cold customers and
one one-shot, on a device with four adaptor slots.  Everything printed is
derived from the run, including the per-customer correctness verdicts.
"""

from __future__ import annotations

import argparse
import json

from .run import run_both
from .types import ServerConfig
from .workload import build_workload

WORKLOAD_KW = dict(
    hot=2,
    cold=3,
    oneshot=1,
    burst=4,
    burst_stride=10,
    hot_cycles=10,
    cold_every=12,
    cold_span=100,
)


def _table(reports: dict) -> str:
    lines = []
    for name, rep in reports.items():
        lines.append(f"[{name}] {rep.policy_label}: {rep.summary_line()}")
        lines.append(
            f"     makespan={rep.makespan}  cold replacements={rep.cold_replacements()}  "
            f"hot replacements={rep.hot_replacements()}  cold evictions={rep.cold_evictions()}"
        )
        lines.append(
            f"     {'customer':<10} {'kind':<8} {'req':>4} {'done':>5} {'ok':>3} "
            f"{'replace':>8} {'victim':>7} {'fail':>5} {'refuse':>7} {'lat_avg':>8}"
        )
        for row in rep.customers:
            lines.append(
                f"     {row.customer:<10} {row.kind:<8} {row.requested:>4} "
                f"{row.completed:>5} {str(row.ok):>3} {row.replacements:>8} "
                f"{row.evicted_as_victim:>7} {row.load_failures:>5} "
                f"{row.capacity_refusals:>7} {row.latency_avg:>8}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="adapterserve.demo", description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--fault", action="store_true", help="inject load failures")
    args = parser.parse_args(argv)

    workload = build_workload(**WORKLOAD_KW)
    config = ServerConfig(fault="deadbeef" if args.fault else "none")
    reports = run_both(workload, config)

    if args.json:
        payload = {
            "workload": workload.name,
            "config": config.describe(),
            "requests": len(workload.requests),
            "fault": config.fault,
            "reports": {name: rep.as_dict() for name, rep in reports.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0 if all(r.ok for r in reports.values()) else 1

    print(f"workload: {workload.name} ({len(workload.requests)} requests)")
    print(f"device:   {config.describe()}")
    print(f"fault:    {config.fault}\n")
    print(_table(reports))
    at, scs = reports["at"], reports["scs"]
    print("comparison:")
    print(f"  total replacements : at={at.total_replacements:>3}  scs={scs.total_replacements:>3}"
          f"  (delta {scs.total_replacements - at.total_replacements:+d})")
    print(f"  cold replacements  : at={at.cold_replacements():>3}  scs={scs.cold_replacements():>3}"
          f"  (delta {scs.cold_replacements() - at.cold_replacements():+d})")
    print(f"  cold evictions     : at={at.cold_evictions():>3}  scs={scs.cold_evictions():>3}")
    print(f"  load failures      : at={at.total_load_failures:>3}  scs={scs.total_load_failures:>3}")
    print(f"  all answers correct: at={at.ok}  scs={scs.ok}")
    return 0 if all(r.ok for r in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
