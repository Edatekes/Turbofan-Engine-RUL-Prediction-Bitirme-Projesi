"""Repository adapter; archived training/model code is left byte-for-byte unchanged.
Examples:
 python scripts/fd001/attention_experiment.py check --experiment cnn_attention_comparison
 python scripts/fd001/attention_experiment.py verify --experiment cnn_self_attention_last
 python scripts/fd001/attention_experiment.py preflight --experiment cnn_self_attention_last --out data/runs/last
 python scripts/fd001/attention_experiment.py run --experiment cnn_self_attention_last --out data/runs/last
"""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/fd001-attention-mpl')
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAMES=['cnn_attention_comparison','cnn_self_attention_last']

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def source_check(name):
    package=ROOT/'experiments/fd001'/name
    manifest=json.loads((package/'package_manifest.json').read_text())
    checked=[]
    for relative,want in manifest['files'].items():
        if relative.startswith(('src/','config/')) or relative in ['scripts/pipeline.py','scripts/verify.py','scripts/preflight.py','scripts/report.py']:
            assert digest(package/relative)==want,f'Archived source mismatch: {relative}'
            checked.append(relative)
    assert {'src/model.py','src/experiment.py','src/common.py','config/fd001_folds.json'}<=set(checked)
    return package,manifest,checked

def package_ids(package, current):
    manifest = json.loads((package/'package_manifest.json').read_bytes())
    return {current, manifest['pre_report_package_sha256']} | {
        manifest[k] for k in ['previous_package_sha256'] if k in manifest
    }

def check_import(name):
    package,manifest,checked=source_check(name);out=ROOT/'results/fd001'/name
    protocol=json.loads((out/'protocol.json').read_text())
    assert protocol['source_sha256']=='963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8'
    assert protocol['package_sha256'] in package_ids(package, digest(package/'package_manifest.json'))
    assert protocol['folds_sha256']==digest(package/'config/fd001_folds.json')
    inventory=json.loads((package/'provenance/imported_results_sha256.json').read_text())
    for relative,want in inventory.items():assert digest(out/relative)==want,f'Imported artifact changed: {relative}'
    expected=525 if name==NAMES[0] else 175
    assert len(list(out.rglob('weights.pt')))==expected
    return dict(passed=True,experiment=name,subset='FD001',source_files_checked=len(checked),imported_files_checked=len(inventory),checkpoints=expected)

def modules(name):
    package,manifest,checked=source_check(name)
    sys.path[:0]=[str(package/'src'),str(package/'scripts'),str(ROOT.parent/'01_veri_yukleme')]
    import common
    import experiment as e
    from cmapss.loader import ensure_data,DEFAULT_DATA_DIR
    raw=ensure_data(DEFAULT_DATA_DIR,'FD001','train')
    assert digest(raw)==manifest['files']['data/train_FD001.txt']
    # Only the raw-data location and archive integrity entry point change.
    # All fit/selection/normalization/model functions stay original.
    expected = [2,3,4,7,8,9,11,12,13,14,15,17,20,21] if raw.name == 'train_FD001.txt' else [2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21]
    if common.SENSORS != expected or e.CONFIG['sensors'] != expected:
        raise ValueError('Sensör sırası kayıtlı deneyle uyuşmuyor.')
    common.data_path=lambda:raw;e.data_path=lambda:raw
    def validate():source_check(name);assert digest(raw)==manifest['files']['data/train_FD001.txt'];return digest(package/'package_manifest.json')
    e.validate_package=validate
    return package,e

def verify(name,out,e):
    package=ROOT/'experiments/fd001'/name
    protocol=json.loads((out/'protocol.json').read_text())
    assert e.CONFIG==protocol['config']
    assert protocol['package_sha256'] in package_ids(package, e.validate_package())
    assert protocol['folds_sha256']==digest(package/'config/fd001_folds.json')
    sys.path.insert(0, str(ROOT / "scripts"))
    from cnn_attention.verification import verify_run
    verify_run(out, e)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','verify','preflight','run','report']);p.add_argument('--experiment',choices=NAMES,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--rebuild-notebook', action='store_true')
    args=p.parse_args()
    if args.rebuild_notebook and args.action != 'report':
        p.error('--rebuild-notebook yalnız report ile kullanılabilir.')
    if args.action=='check':print(json.dumps(check_import(args.experiment),indent=2));return
    package,e=modules(args.experiment)
    default=ROOT/'results/fd001'/args.experiment
    out=default if args.out is None else args.out.resolve()
    if args.action=='verify':
        if out==default:check_import(args.experiment)
        verify(args.experiment,out,e);return
    if args.out is None or out.is_relative_to(ROOT/'results'):
        p.error('Yeni eğitim için --out data/runs/... kullanın; arşiv sonuçlarına eğitim yazılmaz.')
    device=e.configure('cpu')
    with e.RunLock(out) as lock:
        if args.action=='report':
            from report import report
            report(out, rebuild_notebook=args.rebuild_notebook)
        elif args.action=='preflight':
            from preflight import preflight
            preflight(out,device)
        else:
            e.run(out,device,lock)
            verify(args.experiment,out,e)
            from report import report
            # Original report expects verification next to training output.
            e.save(out/'verification.json',json.loads((out/'repository_audit/verification.json').read_text()))
            report(out)
if __name__=='__main__':main()
