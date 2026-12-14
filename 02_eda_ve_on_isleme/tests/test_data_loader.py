import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import data_loader as loader


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write_rows(self, rows):
        path = self.root / 'sample.txt'
        path.write_text('\n'.join(' '.join(map(str, row)) for row in rows) + '\n')
        return path

    def test_preserves_values_and_column_roles(self):
        rows = [[1, 1] + [float(i) for i in range(24)], [1, 2] + [2.5] * 24]
        frame = loader.read_cmapss_file(self.write_rows(rows))
        self.assertEqual(frame.columns.tolist(), loader.COLUMN_NAMES)
        self.assertEqual(frame.to_numpy().tolist(), rows)
        self.assertEqual(len(frame.columns), 26)
        self.assertNotIn('RUL', frame.columns)

    def test_rejects_invalid_raw_structure_without_repair(self):
        row = [1, 1] + [0] * 24
        cases = {
            'wrong_column_count': [row[:-1]],
            'nonfinite': [[1, 1, float('inf')] + [0] * 23],
            'fractional_id': [[1.5, 1] + [0] * 24],
            'zero_cycle': [[1, 0] + [0] * 24],
            'duplicate': [row, row],
            'out_of_order': [[1, 2] + [0] * 24, row],
            'cycle_gap': [row, [1, 3] + [0] * 24],
        }
        for name, rows in cases.items():
            with self.subTest(name=name):
                path = self.write_rows(rows)
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    loader.read_cmapss_file(path)
                self.assertEqual(path.read_bytes(), before)

    def test_existing_structurally_valid_wrong_version_is_rejected(self):
        data = self.root / 'raw'
        data.mkdir()
        p = data / 'train_FD001.txt'
        p.write_text('1 1 ' + '0 ' * 24 + '\n')
        with patch.object(loader, 'download_dataset') as download:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                loader.load_data(data, auto_download=False)
            download.assert_not_called()

    def test_no_download_mode_does_not_access_network(self):
        with patch.object(loader.urllib.request, 'urlopen') as network:
            with self.assertRaises(FileNotFoundError):
                loader.load_data(self.root, auto_download=False)
            network.assert_not_called()

    def test_only_requested_split_is_acquired(self):
        with patch.object(loader, 'download_dataset') as download:
            with self.assertRaises(ValueError):
                loader.ensure_data(self.root, 'FD001', auto_download=True)
            download.assert_called_once_with(self.root.resolve(), ['train_FD001.txt'])

    def test_unknown_subset_and_split_are_rejected(self):
        for subset, split in [('FD005', 'train'), ('FD001', 'RUL')]:
            with self.assertRaises(ValueError):
                loader.load_data(self.root, subset, split)

    def test_bad_cached_archive_is_not_overwritten(self):
        archive = self.root / 'CMAPSSData.zip'
        archive.write_bytes(b'wrong archive')
        with self.assertRaises(ValueError):
            loader.download_dataset(self.root / 'data', ['train_FD001.txt'])
        self.assertEqual(archive.read_bytes(), b'wrong archive')
        self.assertFalse((self.root / 'data').exists())


if __name__ == '__main__':
    unittest.main()
