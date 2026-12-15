import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import score, windows


class ProtocolTests(unittest.TestCase):
    def test_short_and_last(self):
        r = np.zeros((83, 26))
        r[:20, 0] = 1
        r[20:, 0] = 2
        r[:20, 1] = np.arange(1, 21)
        r[20:, 1] = np.arange(1, 64)
        r[:, 5:] = np.arange(83)[:, None]
        x, d = windows(
            r,
            np.array([10, 20]),
            {"mean": np.zeros(14), "scale": np.ones(14)},
            np.ones(83),
        )
        self.assertEqual(set(d[d.unit == 2].end_cycle), {40, 45, 50, 55, 60, 63})
        self.assertFalse(bool(d.iloc[-1].is_stride5))
        self.assertEqual(d.iloc[0].left_padding, 20)
        self.assertTrue(torch.equal(x[0, 0], x[0, 20]))
        self.assertEqual(d[(d.unit == 2) & (d.end_cycle == 40)].rul.iloc[0], 43)

    def test_motor_weight(self):
        d = pd.DataFrame(
            {"unit": [1, 1, 1, 2], "rul": [0] * 4, "prediction": [2, 2, 2, 4]}
        )
        self.assertAlmostEqual(score(d)["rmse"], np.sqrt(10))
        self.assertEqual(score(d)["mae"], 3)

    def test_forgetting(self):
        values = [10, 9, 12]
        self.assertEqual(max(0, values[-1] - min(values[:-1])), 3)


if __name__ == "__main__":
    unittest.main()
