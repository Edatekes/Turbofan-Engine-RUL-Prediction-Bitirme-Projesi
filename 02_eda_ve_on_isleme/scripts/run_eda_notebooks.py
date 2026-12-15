"""Execute all five EDA notebooks, saving only on explicit request."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notebook_io import publish_notebook, rebuild_requested

import hashlib
import json
import os
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.venv' / 'mplconfig'))
os.environ.setdefault('IPYTHONDIR', str(ROOT / '.venv' / 'ipython'))
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(ROOT / '.venv' / 'jupyter-runtime'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
# Inline figures are selected by notebook cells, not a globally forced Agg backend.
import nbformat
from nbclient import NotebookClient


def main():
    rebuild = rebuild_requested()
    records = []
    for path in sorted((ROOT / 'notebooks').glob('0[1-5]_eda*.ipynb')):
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        NotebookClient(nb, timeout=600, kernel_name='python3',
                       resources={'metadata': {'path': str(ROOT)}}).execute()
        cells = [cell for cell in nb.cells if cell.cell_type == 'code']
        assert all(cell.execution_count is not None for cell in cells)
        assert not any(out.output_type == 'error' for cell in cells for out in cell.outputs)
        images = sum('image/png' in out.get('data', {}) for cell in cells for out in cell.outputs)
        assert images > 0, f'No embedded charts: {path.name}'
        publish_notebook(path, nb, rebuild=rebuild)
        record = {'notebook': path.name, 'code_cells': len(cells),
                  'embedded_png_outputs': images, 'status': 'passed'}
        records.append(record)
        print(json.dumps(record), flush=True)
    assert len(records) == 5
    packages = ['numpy', 'pandas', 'scipy', 'matplotlib', 'scikit-learn',
                'threadpoolctl', 'ipython', 'ipykernel', 'nbformat', 'nbclient', 'nbconvert']
    sources = list((ROOT / 'src').glob('*.py')) + [ROOT / 'requirements-eda.txt', ROOT / 'requirements.txt']
    payload = {'python': sys.version.split()[0], 'packages': {p: version(p) for p in packages},
               'notebooks': records, 'test_data_used': False,
               'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (ROOT / 'reports' / 'eda_execution.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
