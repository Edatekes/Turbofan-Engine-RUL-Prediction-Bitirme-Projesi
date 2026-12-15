"""Prepare FD001's agreed sensor columns and raw RUL; no fitted transforms."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENSOR_IDS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
FEATURES = [f"sensor_{i}" for i in SENSOR_IDS]
