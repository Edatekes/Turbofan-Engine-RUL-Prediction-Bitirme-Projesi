"""Real subprocess and file-system checks, also runnable with Windows Python."""

import json
import runpy
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rul_runtime import portable_hashes, unlock_run


class RuntimeTests(unittest.TestCase):
    def test_portable_file_records(self):
        raw = {"task_1\\state.pt": "a", "task_2/scaler.json": "b"}
        keys = portable_hashes(json.loads(json.dumps(raw)))
        self.assertEqual(keys, {"task_1/state.pt": "a", "task_2/scaler.json": "b"})
        self.assertEqual(
            PureWindowsPath("task_1", "state.pt").as_posix(), "task_1/state.pt"
        )
        for invalid in ({"../x": "a"}, {"C:\\x": "a"}, {"a/b": "a", "a\\b": "b"}):
            with self.assertRaises(ValueError):
                portable_hashes(invalid)

    def test_live_and_exited_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            lock = out / ".run_lock"
            lock.mkdir()
            checkpoint = out / "weights.pt"
            checkpoint.write_bytes(b"keep")
            owner = lock / "owner.json"
            with subprocess.Popen(
                [sys.executable, "-c", "input()"], stdin=subprocess.PIPE
            ) as child:
                owner.write_text(
                    json.dumps(
                        dict(pid=child.pid, host=socket.gethostname(), token="test")
                    )
                )
                with self.assertRaises(SystemExit):
                    unlock_run(out, True)
                self.assertIsNone(child.poll())
                self.assertTrue(owner.exists())
                child.communicate(b"done\n", timeout=20)
            with self.assertRaises(SystemExit):
                unlock_run(out, False)
            unlock_run(out, True)
            self.assertFalse(lock.exists())
            self.assertEqual(checkpoint.read_bytes(), b"keep")

    def test_process_locks(self):
        probe = """
import runpy, sys
from pathlib import Path
lock = runpy.run_path(sys.argv[1])['process_lock']
try:
    with lock(Path(sys.argv[2])):
        pass
except OSError:
    sys.exit(9)
"""
        root = Path(__file__).resolve().parents[1]
        for module in (
            "06_gru/src/gru_lock.py",
            "09_surekli_ogrenme/dosya_kilidi.py",
            "sürekli_ögrenme2/dosya_kilidi.py",
        ):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "run.lock"
                command = [sys.executable, "-c", probe, str(root / module)]
                with runpy.run_path(str(root / module))["process_lock"](path):
                    self.assertEqual(
                        subprocess.run(command + [str(path)], timeout=20).returncode, 9
                    )
                    subprocess.run(
                        command + [str(path.with_name("other.lock"))],
                        check=True,
                        timeout=20,
                    )
                subprocess.run(command + [str(path)], check=True, timeout=20)

    def test_unverifiable_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / ".run_lock"
            lock.mkdir()
            for record in (
                "{",
                "{}",
                json.dumps(dict(host="remote-host", pid=os.getpid(), token="other")),
            ):
                (lock / "owner.json").write_text(record)
                with self.assertRaises(SystemExit):
                    unlock_run(tmp, True)
                self.assertTrue(lock.exists())


if __name__ == "__main__":
    unittest.main()
