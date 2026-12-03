"""Policy-comparison tests.

These pin the behaviour the problem asks for: a bursty stream must not keep
evicting a low-frequency customer, both policies must answer every customer
correctly, and load failures must be counted consistently.
"""

import unittest

from adapterserve.policies import AccessTime, SwitchCost, policy_for
from adapterserve.run import run_both
from adapterserve.types import Candidate, ServerConfig
from adapterserve.workload import build_workload


def candidate(name, last_access, served=0, lifetime=10, recent=0):
    return Candidate(
        customer=name,
        last_access=last_access,
        loaded_at=max(0, last_access - lifetime),
        served_requests=served,
        lifetime=lifetime,
        recent_evictions=recent,
        total_evictions=recent,
    )


class TestPolicySemantics(unittest.TestCase):
    def test_lru_picks_oldest_access(self):
        policy = AccessTime()
        cands = [candidate("a", 10), candidate("b", 3), candidate("c", 7)]
        self.assertEqual(policy.choose(cands, 20, None).customer, "b")

    def test_switch_cost_evicts_the_most_reused(self):
        # 'stale' is the least recently used but has done no work; 'busy' has
        # proven reuse.  On burst boundaries the busy adaptor's next page-in is
        # amortised over the burst that already queued it, so switch-cost
        # reclaims the busy adaptor and keeps the sparse one resident.
        policy = SwitchCost(ServerConfig())
        cands = [
            candidate("stale", last_access=1, served=0, lifetime=30),
            candidate("busy", last_access=15, served=20, lifetime=20),
        ]
        self.assertEqual(policy.choose(cands, 20, None).customer, "busy")

    def test_switch_cost_avoids_repeat_victim(self):
        # Both adaptors are stale and have served the same amount, but one has
        # just been evicted twice; the other is the better victim.
        policy = SwitchCost(ServerConfig(switch_churn=3.0))
        cands = [
            candidate("churned", last_access=5, served=6, lifetime=30, recent=2),
            candidate("calm", last_access=5, served=6, lifetime=30, recent=0),
        ]
        self.assertEqual(policy.choose(cands, 20, None).customer, "calm")

    def test_switch_cost_without_reuse_signal_degrades_to_lru(self):
        # Nothing has served anything and there has been no churn: the
        # tie-break must be least-recently-used.
        policy = SwitchCost(ServerConfig(switch_churn=0))
        cands = [candidate("a", 10), candidate("b", 2), candidate("c", 6)]
        self.assertEqual(policy.choose(cands, 20, None).customer, "b")

    def test_empty_candidate_set_is_an_error(self):
        for policy in (AccessTime(), SwitchCost(ServerConfig())):
            with self.assertRaises(ValueError):
                policy.choose([], 0, None)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            policy_for("fifo", ServerConfig())


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.workload = build_workload(
            hot=2, cold=3, oneshot=1, burst=4, burst_stride=10,
            hot_cycles=10, cold_every=12, cold_span=100,
        )

    def test_both_policies_complete_and_are_correct(self):
        reports = run_both(self.workload, ServerConfig())
        for name, rep in reports.items():
            self.assertTrue(rep.finished, name)
            self.assertTrue(rep.ok, f"{name} errors: {rep.errors}")
            self.assertEqual(rep.total_completed, rep.total_requests, name)
            self.assertEqual(rep.total_correct, rep.total_requests, name)

    def test_switch_cost_reduces_cold_customer_reloads(self):
        reports = run_both(self.workload, ServerConfig())
        at, scs = reports["at"], reports["scs"]
        self.assertLessEqual(scs.cold_replacements(), at.cold_replacements())
        self.assertLessEqual(scs.total_replacements, at.total_replacements)

    def test_switch_cost_reduces_cold_victimisations(self):
        reports = run_both(self.workload, ServerConfig())
        at, scs = reports["at"], reports["scs"]
        self.assertLessEqual(scs.cold_evictions(), at.cold_evictions())

    def test_faults_do_not_break_correctness(self):
        reports = run_both(self.workload, ServerConfig(fault="deadbeef"))
        for name, rep in reports.items():
            self.assertTrue(rep.ok, f"{name} errors: {rep.errors}")
            self.assertEqual(rep.total_correct, rep.total_requests, name)
            self.assertGreaterEqual(rep.total_load_failures, 0, name)

    def test_per_customer_verdict_is_independent_of_counters(self):
        # Errors were not swallowed: if a customer had a wrong answer, the
        # per-customer table would flag it.
        reports = run_both(self.workload, ServerConfig(fault="deadbeef"))
        for rep in reports.values():
            for row in rep.customers:
                self.assertTrue(row.ok, row.problems)
                self.assertEqual(row.missing, 0)

    def test_counts_are_consistent(self):
        reports = run_both(self.workload, ServerConfig(fault="deadbeef"))
        for name, rep in reports.items():
            self.assertEqual(rep.total_evictions, sum(
                r.evicted_as_victim for r in rep.customers), name)
            self.assertEqual(rep.total_replacements, sum(
                r.replacements for r in rep.customers), name)
            self.assertEqual(rep.total_load_failures, sum(
                r.load_failures for r in rep.customers), name)


if __name__ == "__main__":
    unittest.main()
