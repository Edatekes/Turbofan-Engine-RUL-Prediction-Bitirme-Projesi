"""Resolve archived package data through the repository adapter during tests."""
import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
p=ROOT/'scripts/fd004/attention_experiment.py'
spec=importlib.util.spec_from_file_location('fd004_attention_adapter',p)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.modules('cnn_attention_4model')
