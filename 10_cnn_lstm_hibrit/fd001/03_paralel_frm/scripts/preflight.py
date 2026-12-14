"""Real-data smoke, restart-equivalence and integrity checks; never outer evaluation."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *

def preflight(out,device):
    raw,x,meta,folds=setup(out,device);i=folds['folds'][0]['inner_folds'][0]
    xx,sc=scale(raw,x,i['training_engines']);checks=[];epoch_seconds=[]
    # Both candidates: identical uninterrupted vs interrupted/resumed training.
    # Small subset of INNER train/validation windows only, never outer engines.
    ids=i['training_engines'][:3];vs=i['validation_engines'][:2]
    mask=meta.unit_number.isin(ids+vs)&(meta.end_cycle<=65)
    mm=meta.loc[mask].reset_index(drop=True);xxx=xx[mask]
    with tempfile.TemporaryDirectory(prefix='lstm_exp01_preflight_') as tmp:
        for c in [CANDIDATES[0],CANDIDATES[-1]]:
            root=Path(tmp)/c['id'];p=root/'continuous';q=root/'resumed'
            for dest in [p,q]:save(dest/'scaler.json',sc)
            a=fit(c,101,xxx,mm,ids,vs,p,device,budget=3)
            fit(c,101,xxx,mm,ids,vs,q,device,budget=3,interrupt_after=1)
            b=fit(c,101,xxx,mm,ids,vs,q,device,budget=3)
            s1=torch.load(p/'weights.pt',weights_only=True);s2=torch.load(q/'weights.pt',weights_only=True)
            assert state_hash(s1)==state_hash(s2)
            pd.testing.assert_frame_equal(pd.read_csv(p/'history.csv'),pd.read_csv(q/'history.csv'),check_exact=True)
            assert a['initial_state_sha256']!=state_hash(s1),'No learning update'
            before=digest(q/'weights.pt');fit(c,101,xxx,mm,ids,vs,q,device,budget=3)
            assert before==digest(q/'weights.pt')
            checks.append(c['id'])
        # Full-size first inner split, two actual epochs per architecture. CPU timing
        # is a diagnostic, not a promise for early-stopping duration.
        for a in ARCHS:
            c=next(c for c in CANDIDATES if c['architecture']==a and c['lr']==.0003)
            p=Path(tmp)/('timing_'+a);save(p/'scaler.json',sc)
            rr=fit(c,101,xx,meta,i['training_engines'],i['validation_engines'],p,device,budget=2)
            epoch_seconds.append(dict(architecture=a,seconds_per_epoch=rr['seconds']/2))
    save(Path(out)/'preflight.json',dict(passed=True,package_sha256=validate_package(),environment=environment(device),
        resume_equivalence_candidates=checks,completed_runs_skipped=True,timing=epoch_seconds,
        official_test_used=False,outer_evaluation_used=False,full_training_started=False))
    print('PREFLIGHT PASSED: 2 uç adayda kesintiden devam birebir; tam eğitim henüz başlamadı.',flush=True)
