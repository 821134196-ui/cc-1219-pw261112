"""Pin the demo's published numbers so they cannot drift silently."""

import unittest

from adapterserve.demo import WORKLOAD_KW
from adapterserve.run import run_both
from adapterserve.types import ServerConfig
from adapterserve.workload import build_workload

# These are the values printed in adapterserve/README.md.
EXPECTED_CLEAN = {
    "at": dict(replacements=35, cold=20, hot=14, cold_evict=18, failures=0),
    "scs": dict(replacements=23, cold=13, hot=9, cold_evict=11, failures=0),
}
EXPECTED_FAULT = {
    "at": dict(replacements=40, cold=24, hot=14, cold_evict=19, failures=7),
    "scs": dict(replacements=32, cold=17, hot=13, cold_evict=12, failures=7),
}


class TestDemoNumbers(unittest.TestCase):
    def _actual(self, fault):
        wl = build_workload(**WORKLOAD_KW)
        reports = run_both(wl, ServerConfig(fault=fault))
        return {
            name: dict(
                replacements=rep.total_replacements,
                cold=rep.cold_replacements(),
                hot=rep.hot_replacements(),
                cold_evict=rep.cold_evictions(),
                failures=rep.total_load_failures,
            )
            for name, rep in reports.items()
        }, reports

    def test_clean_numbers_match_readme(self):
        actual, reports = self._actual("none")
        self.assertEqual(actual, EXPECTED_CLEAN)
        for rep in reports.values():
            self.assertTrue(rep.ok)
            self.assertEqual(rep.total_requests, 104)

    def test_fault_numbers_match_readme(self):
        actual, reports = self._actual("deadbeef")
        self.assertEqual(actual, EXPECTED_FAULT)
        for rep in reports.values():
            self.assertTrue(rep.ok)
            self.assertEqual(rep.total_correct, 104)


if __name__ == "__main__":
    unittest.main()
