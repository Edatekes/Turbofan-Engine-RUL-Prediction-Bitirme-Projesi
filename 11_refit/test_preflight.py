"""Check phase ordering with test doubles. No training or input data."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
import checkpoints


class PreflightTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.engine = Mock()
        self.rows = [dict(fold=n, seed=101) for n in (1, 2)]
        self.config = {"folds": [dict(training_engines=[n]) for n in (1, 2)]}
        self.first = self.base / "fold_1/seed_101"
        self.first.mkdir(parents=True)
        self.second = self.base / "fold_2/seed_101"

    def execute(self, action):
        run.execute(
            SimpleNamespace(action=action, seed=101, fold=None),
            self.base,
            self.engine,
            "cnn",
            "fd001",
            "cnn_flatten",
            self.rows,
            self.config,
            False,
            False,
        )

    def test_missing_last_model(self):
        with self.assertRaisesRegex(SystemExit, "fold_2"):
            self.execute("test")
        self.engine.train.assert_not_called()
        self.engine.evaluate.assert_not_called()

    def test_bad_last_model(self):
        self.second.mkdir(parents=True)
        with patch("checkpoints.validate", side_effect=[None, ValueError("corrupt")]):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                self.execute("test")
        self.engine.evaluate.assert_not_called()

    def test_all_finishes_missing_models_before_inference(self):
        events = []
        self.engine.train.side_effect = lambda *a: events.append("train")

        def fail(*args):
            events.append("test")
            raise RuntimeError("stop")

        self.engine.evaluate.side_effect = fail
        with patch(
            "checkpoints.validate", side_effect=lambda *a: events.append("validate")
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.execute("all")
        self.assertEqual(events, ["validate", "train", "validate", "test"])
        self.assertTrue((self.second / "complete.json").is_file())
        self.assertFalse(list(self.base.rglob("official_test")))

    def test_scaler(self):
        state = {"fitted_engines": [1, 3], "mean": [0.0], "scale": [1.0]}
        checkpoints.validate_scaler(state, [1, 3], (1,))
        with self.assertRaises(ValueError):
            checkpoints.validate_scaler(state, [1, 2], (1,))
        state["scale"] = [0.0]
        with self.assertRaises(ValueError):
            checkpoints.validate_scaler(state, [1, 3], (1,))
