from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from attention_reports import main

ARCHS = ("lstm_flatten", "lstm_self_attention_flatten",
         "lstm_self_attention_pooling", "lstm_self_attention_last")


def experiment_name(dataset, arch):
    return arch


if __name__ == "__main__":
    main(ROOT, "LSTM", ARCHS, experiment_name, project=False)
