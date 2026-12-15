import subprocess
import sys
from pathlib import Path

from gru_lock import process_lock


def test_lock_is_exclusive_and_released(tmp_path):
    script = """
from pathlib import Path
import sys
from gru_lock import process_lock
try:
    with process_lock(Path(sys.argv[1])):
        pass
except OSError:
    sys.exit(9)
"""
    def probe(path):
        return subprocess.run([sys.executable, "-c", script, str(path)],
                              cwd=Path(__file__).resolve().parents[1] / "src",
                              timeout=15).returncode

    path = tmp_path / "run.lock"
    with process_lock(path):
        assert probe(path) == 9
        assert probe(tmp_path / "other.lock") == 0
    assert probe(path) == 0
