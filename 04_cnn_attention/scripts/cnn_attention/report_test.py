from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from attention_reports import main
from layout import ARCHS, experiment_name


if __name__ == "__main__":
    main(ROOT, "CNN", ARCHS, experiment_name, project=False)
