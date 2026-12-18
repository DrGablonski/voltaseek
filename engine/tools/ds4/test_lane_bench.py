import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import lane_bench


class DriverTest(unittest.TestCase):
    def run_script(self, commands, results, ready="READY slots=2"):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(ready + "\n" + results))
        log = io.StringIO()
        with redirect_stdout(log):
            status = lane_bench.drive(proc, ["0,1", "0,2"], commands.splitlines())
        return status, proc.stdin.getvalue(), [json.loads(row) for row in log.getvalue().splitlines()]

    def test_solo_mismatch(self):
        status, sent, rows = self.run_script(
            "SOLO 1 4 0.30 0,2\nQUIT\nSOLO 2 4 0 2",
            "SOLO tps=10\nIDS 42 17\nDONE min_rows=0 solo_splits=0 pair_splits=0\n"
            "SOLO tps=14\nIDS 42 18\nDONE min_rows=2 solo_splits=1 pair_splits=0\n")
        self.assertEqual(status, 1)
        self.assertEqual(sent, "SOLO 0 4 0.30 0,1\nSOLO 2 4 0.30 0,1\n")
        self.assertTrue(rows[1]["same"])
        self.assertFalse(rows[2]["same"])
        self.assertNotIn("IDS", str(rows))

    def test_cpu(self):
        status, sent, rows = self.run_script(
            "CPU 0 1\nSOLO 1 4 0 0\nCPU 1 0\nSOLO 1 4 0 0",
            "CPU iq1_lut=0 iq2_fast=1\nSOLO tps=10\nIDS 42 17\nDONE min_rows=0 solo_splits=0 pair_splits=0\n"
            "CPU iq1_lut=1 iq2_fast=0\nSOLO tps=12\nIDS 42 18\nDONE min_rows=0 solo_splits=0 pair_splits=0\n")
        self.assertEqual(status, 1)
        self.assertIn("CPU 1 0\n", sent)
        self.assertEqual(rows[2]["iq2_fast"], "1")
        self.assertEqual(rows[4]["iq1_lut"], "1")
        self.assertFalse(rows[4]["same"])
        for reply in ("ERROR unavailable", "CPU iq1_lut=0 iq2_fast=1"):
            status, sent, _ = self.run_script("CPU 1 0\nSOLO 1 4 0 0", reply + "\n")
            self.assertEqual(status, 1)
            self.assertEqual(sent, "CPU 1 0\n")

    def test_pair(self):
        status, _, rows = self.run_script(
            "PAIR 2 4 0 3",
            "IDS 12\nIDS 13\nreport\nDONE min_rows=3 solo_splits=4 pair_splits=3\n")
        self.assertEqual(status, 0)
        self.assertEqual(rows[1]["details"], ["report"])

    def test_eager_and_replay_same_engine(self):
        result = "SOLO tps=10\nIDS 42\nDONE min_rows=2 solo_splits=2 pair_splits=0 "
        status, sent, rows = self.run_script(
            "SOLO 1 32 0 2e,2g",
            result + "eager=1 graph_launches=0\n" + result + "eager=0 graph_launches=320 replays=1\n")
        self.assertEqual(status, 0)
        self.assertEqual(sent, "SOLO 2 32 0 0,1 eager\nSOLO 2 32 0 0,1\n")
        self.assertTrue(rows[2]["covered"])

    def test_pair_requires_pair_replay(self):
        for counters in ("graph_launches=0", "graph_launches=160 replays=1 pair_replays=0"):
            status, _, rows = self.run_script(
                "PAIR 2 16 0 2g",
                "IDS 12\nIDS 13\nDONE min_rows=2 solo_splits=2 pair_splits=3 " + counters + "\n")
            self.assertEqual(status, 1)
            self.assertFalse(rows[1]["covered"])

    def test_fly_checks_draft_outputs_without_logging_ids(self):
        result = ("IDS 12\nIDS 13\n" + "FLY_IDS 100 101\n" * 6 +
                  "DONE min_rows=2 solo_splits=3 pair_splits=2\n")
        status, _, rows = self.run_script(
            "PAIR 2 4 0 2,2", result + result.replace("101", "102", 1), "READY slots=2 fly=1")
        self.assertEqual(status, 1)
        self.assertFalse(rows[2]["same"])
        self.assertNotIn("IDS", str(rows))

    def test_bad_input_and_recovery(self):
        status, sent, rows = self.run_script(
            "SOLO 3 4 0 2\nPAIR 1 4 0 1\nSOLO 2 4 0 0",
            "ERROR invalid mode\nSOLO tps=1\nIDS 5\nDONE min_rows=0 solo_splits=0 pair_splits=0\n")
        self.assertEqual(status, 1)
        self.assertEqual(sent.count("\n"), 2)
        self.assertEqual([row["event"] for row in rows], ["ready", "error", "error", "SOLO"])

    def test_eof(self):
        with self.assertRaises(RuntimeError):
            self.run_script("SOLO 1 4 0 2", "SOLO tps=2\n")


if __name__ == "__main__":
    unittest.main()
