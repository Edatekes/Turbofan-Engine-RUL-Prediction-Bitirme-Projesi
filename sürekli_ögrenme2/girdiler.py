"""Sürekli öğrenmede görev verisi ve FD001 başlangıç modeli yolları."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rul_runtime import portable_hashes

RAW = REPO / "01_veri_yukleme/data/raw/CMAPSSData"
sys.path.insert(0, str(REPO / "04_cnn_attention"))
from task1 import CNN, task1_dir, source_hashes
