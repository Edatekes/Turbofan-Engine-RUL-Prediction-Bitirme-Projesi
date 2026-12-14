"""Run FD001, then FD002, then FD004. Inference/reporting only."""
import subprocess,sys
from pathlib import Path
from layout import ARCHS,DATASETS,REPO
for ds in DATASETS:
    for arch in ARCHS:
        subprocess.run([sys.executable,str(Path(__file__).with_name('official_test.py')),'--dataset',ds,'--architecture',arch],cwd=REPO,check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('report_test.py')),'--dataset',ds],cwd=REPO,check=True)

subprocess.run([sys.executable,str(Path(__file__).with_name('report_project.py'))],cwd=REPO,check=True)
