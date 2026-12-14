import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT.parent / '02_eda_ve_on_isleme'
sys.path.insert(0, str(EDA / 'src'))


def result_dir(dataset):
    return Path(os.environ.get('GRU_RUNS', ROOT / 'runs')) / dataset
