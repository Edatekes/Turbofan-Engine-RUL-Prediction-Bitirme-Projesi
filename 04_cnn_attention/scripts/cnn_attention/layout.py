"""Explicit dataset/architecture mapping; never fall back to a different model."""
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
ARCHS=['cnn_flatten','cnn_self_attention_flatten','cnn_self_attention_pooling','cnn_self_attention_last']
DATASETS=['fd001','fd002','fd004']
def experiment_name(dataset,architecture):
    if dataset not in DATASETS or architecture not in ARCHS:raise ValueError((dataset,architecture))
    if dataset=='fd001':return 'cnn_self_attention_last' if architecture==ARCHS[3] else 'cnn_attention_comparison'
    return 'cnn_attention_4model'
def training_dir(dataset,architecture):return REPO/'results'/dataset/experiment_name(dataset,architecture)
def result_dir(dataset,architecture):return training_dir(dataset,architecture)/'official_test'/architecture
def report_dir(dataset):return training_dir(dataset,ARCHS[0])/'official_test'

def format_markdown(lines):
    """Separate tables from preceding prose without splitting their rows."""
    result=[]
    for line in lines:
        if line.startswith('|') and result and result[-1] and not result[-1].startswith('|'):
            result.append('')
        result.append(line)
    return '\n'.join(result)+'\n'
