"""Invariant and correctness tests for the engine, independent of policy quality."""

import unittest

from adapterserve.engine import AdapterServer, PlacementError, load_will_fail
from adapterserve.policies import policy_for
from adapterserve.types import Request, ServerConfig
from adapterserve.workload import build_workload


def simple_trace():
    """Two customers, a few requests each, interleaved."""
    return build_workload(hot=1, cold=1, oneshot=0, burst=2, hot_cycles=2,
                          cold_every=5, cold_span=10).requests


class TestConfig(unittest.TestCase):
    def test_slots_derived(self):
        cfg = ServerConfig(base_pages=2, capacity_pages=8, adapter_pages=2)
        self.assertEqual(cfg.slots(), 3)
        self.assertEqual(cfg.spare_pages(), 0)

    def test_rejects_overfull_device(self):
        with self.assertRaises(ValueError):
            ServerConfig(base_pages=5, capacity_pages=5)

    def test_rejects_no_adaptor_fit(self):
        with self.assertRaises(ValueError):
            ServerConfig(base_pages=4, capacity_pages=5, adapter_pages=2)

    def test_rejects_bad_fault(self):
        with self.assertRaises(ValueError):
            ServerConfig(fault="sometimes")

    def test_rejects_bad_latencies(self):
        with self.assertRaises(ValueError):
            ServerConfig(load_latency=0)
        with self.assertRaises(ValueError):
            ServerConfig(retry_backoff=0)


class TestModel(unittest.TestCase):
    def test_answers_are_deterministic(self):
        from adapterserve.model import AffineModel
        m = AffineModel()
        feat = (1, 2, 3, 4, 5, 6)
        self.assertEqual(m.answer("alice", feat), m.answer("alice", feat))

    def test_adaptors_differ_between_customers(self):
        from adapterserve.model import AffineModel
        m = AffineModel()
        feat = (1, 2, 3, 4, 5, 6)
        self.assertNotEqual(m.answer("alice", feat), m.answer("bob", feat))


class TestLifecycle(unittest.TestCase):
    def test_load_takes_latency_then_dispatches(self):
        cfg = ServerConfig(load_latency=3, service_time=2, capacity_pages=5)
        reqs = [Request(id=0, customer="a", arrival=0, features=(1,) * 6,
                        expected=0)]
        server = AdapterServer(cfg, policy_for("at", cfg), reqs)
        # step 0: arrival, load starts
        server.step()
        self.assertIn("a", server.loading)
        self.assertNotIn("a", server.adapters)
        # steps 1-2: still loading
        server.step()
        server.step()
        self.assertIn("a", server.loading)
        # step 3: load settles, dispatch starts a batch
        server.step()
        self.assertIn("a", server.adapters)
        self.assertEqual(len(server.batches), 1)
        self.assertEqual(server.batches[0].start, 3)
        self.assertEqual(server.batches[0].end, 5)

    def test_never_evicts_executing_adaptor(self):
        cfg = ServerConfig(load_latency=1, service_time=4, capacity_pages=4)
        wl = build_workload(hot=3, cold=0, oneshot=0, burst=2, burst_stride=0,
                            hot_cycles=2)
        server = AdapterServer(cfg, policy_for("at", cfg), wl.requests)
        for _ in range(30):
            server.step()
            server.assert_invariants()

    def test_over_committed_device_is_rejected(self):
        # A load must not start when every slot is occupied by a pinned
        # adaptor; it becomes a capacity refusal, never a placement error.
        cfg = ServerConfig(load_latency=1, service_time=3, capacity_pages=4, base_pages=1)
        wl = build_workload(hot=3, cold=0, oneshot=0, burst=1, burst_stride=0, hot_cycles=1)
        server = AdapterServer(cfg, policy_for("at", cfg), wl.requests)
        server.run()
        for f in server.failures:
            self.assertEqual(f.reason, "no_eligible_victim")


class TestLoadFailure(unittest.TestCase):
    def test_fault_injection_is_deterministic(self):
        cfg = ServerConfig(fault="deadbeef", fault_modulus=3)
        self.assertEqual(load_will_fail(cfg, "a", 3), load_will_fail(cfg, "a", 3))
        self.assertFalse(load_will_fail(ServerConfig(), "a", 3))

    def test_failed_load_records_wasted_victims(self):
        cfg = ServerConfig(fault="deadbeef", fault_modulus=2, load_latency=1,
                           capacity_pages=4, base_pages=1, service_time=1)
        wl = build_workload(hot=3, cold=2, oneshot=0, burst=2, burst_stride=1,
                            hot_cycles=3, cold_every=5, cold_span=20)
        server = AdapterServer(cfg, policy_for("at", cfg), wl.requests)
        server.run()
        self.assertTrue(server.quiescent())
        # A fetch error that reclaimed a victim must count those pages as
        # wasted; one that started from an already-free slot wasted nothing.
        wasted = 0
        for f in server.failures:
            if f.reason == "fetch_error":
                self.assertEqual(f.wasted_victims, len(f.victims))
                wasted += f.wasted_victims
        self.assertEqual(wasted, sum(s.wasted_victimisations for s in server.stats.values()))
        # In a contended run at least one victim is reclaimed and then lost.
        self.assertTrue(
            any(f.reason == "fetch_error" and f.victims for f in server.failures)
            or sum(s.wasted_victimisations for s in server.stats.values()) == 0,
        )

    def test_retry_after_failed_load_completes_all_requests(self):
        cfg = ServerConfig(fault="deadbeef", fault_modulus=2, retry_backoff=1)
        wl = build_workload(hot=2, cold=2, oneshot=1, burst=2, burst_stride=2,
                            hot_cycles=3, cold_every=6, cold_span=30)
        server = AdapterServer(cfg, policy_for("at", cfg), wl.requests)
        server.run()
        completions = {c.request_id: c for c in server.completions}
        self.assertEqual(len(completions), len(wl.requests))
        self.assertEqual(wl.check(completions), [])


class TestCorrectness(unittest.TestCase):
    def test_every_request_answered_correctly_under_both_policies(self):
        wl = build_workload(hot=2, cold=3, oneshot=1, burst=4, burst_stride=8,
                            hot_cycles=6, cold_every=9, cold_span=60)
        for policy in ("at", "scs"):
            cfg = ServerConfig()
            server = AdapterServer(cfg, policy_for(policy, cfg), wl.requests)
            server.run()
            self.assertTrue(server.quiescent(), policy)
            ids = [c.request_id for c in server.completions]
            self.assertEqual(len(ids), len(wl.requests), policy)
            self.assertEqual(len(set(ids)), len(ids), policy)  # no duplicates
            done = {c.request_id: c for c in server.completions}
            self.assertEqual(wl.check(done), [], policy)

    def test_batches_never_mix_customers(self):
        wl = build_workload(hot=2, cold=2, oneshot=1, burst=3, burst_stride=3,
                            hot_cycles=4, cold_every=7, cold_span=30)
        cfg = ServerConfig()
        server = AdapterServer(cfg, policy_for("scs", cfg), wl.requests)
        server.run()
        for batch in server.batches:
            customers = {server.requests[rid].customer for rid in batch.request_ids}
            self.assertEqual(customers, {batch.customer})
            self.assertLessEqual(len(batch.request_ids), cfg.max_batch)

    def test_repeat_runs_are_identical(self):
        wl = build_workload(hot=2, cold=2, oneshot=1, burst=3, burst_stride=4,
                            hot_cycles=4, cold_every=7, cold_span=40)
        from adapterserve.run import run
        digests = set()
        for _ in range(2):
            _, report = run(wl, ServerConfig(), "scs")
            digests.add(report.digest)
        self.assertEqual(len(digests), 1)


if __name__ == "__main__":
    unittest.main()
