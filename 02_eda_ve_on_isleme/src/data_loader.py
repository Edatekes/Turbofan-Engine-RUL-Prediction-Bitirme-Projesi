"""EDA modüllerine ortak C-MAPSS veri yükleyicisini sunar."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01_veri_yukleme"))
from cmapss import loader

sys.modules[__name__] = loader
