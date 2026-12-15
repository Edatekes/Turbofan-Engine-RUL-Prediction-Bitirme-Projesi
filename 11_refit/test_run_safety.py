"""Run with python test_run_safety.py. No training, data or weights required."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SHARED = Path(__file__).resolve().parent / "shared"
sys.path.insert(0, str(SHARED))
from run_safety import experiment_lock, staged_results

PROBE = """
from pathlib import Path
import os, sys
sys.path.insert(0,sys.argv[1])
from run_safety import experiment_lock, staged_results
base = Path(sys.argv[2])
try:
    with experiment_lock(base):
        if sys.argv[3] == 'crash':
            replace = os.replace
            def interrupt(src,dst):
                replace(src,dst)
                if Path(dst).name == 'metrics.json':
                    os._exit(13)
            os.replace = interrupt
            with staged_results(base) as stage:
                (stage/'metrics.json').write_bytes(b'new')
except RuntimeError:
    sys.exit(9)
"""


class PublicationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.old = self.base / "metrics.json"
        self.old.write_bytes(b"original")

    def probe(self, base, mode="lock"):
        return subprocess.run(
            [sys.executable, "-c", PROBE, str(SHARED), str(base), mode], timeout=20
        ).returncode

    def test_lock_scope(self):
        with experiment_lock(self.base):
            self.assertEqual(self.probe(self.base), 9)
            self.assertEqual(self.probe(self.base / "other"), 0)
        self.assertEqual(self.probe(self.base), 0)

    def test_abrupt_exit_and_recovery(self):
        self.assertEqual(self.probe(self.base, "crash"), 13)
        with experiment_lock(self.base):
            self.assertEqual(self.old.read_bytes(), b"original")
            self.assertFalse((self.base / ".publication.json").exists())

    def test_mid_publication_error(self):
        replace = os.replace

        def fail(src, dst):
            if Path(dst).name == "summary.csv":
                raise PermissionError("busy")
            return replace(src, dst)

        with experiment_lock(self.base), patch("os.replace", side_effect=fail):
            with self.assertRaises(PermissionError), staged_results(self.base) as stage:
                for name in ("metrics.json", "scores.csv", "summary.csv"):
                    (stage / name).write_bytes(b"new")
        self.assertEqual(self.old.read_bytes(), b"original")
        self.assertFalse((self.base / "scores.csv").exists())

    def test_failed_evaluation(self):
        with self.assertRaises(ValueError), staged_results(self.base) as stage:
            (stage / "metrics.json").write_bytes(b"new")
            raise ValueError("incomplete")
        self.assertEqual(self.old.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
