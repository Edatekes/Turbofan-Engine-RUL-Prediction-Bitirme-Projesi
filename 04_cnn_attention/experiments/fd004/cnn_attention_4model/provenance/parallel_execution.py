"""Two independent inner-split workers, unchanged archived fit and selection.
Parent holds the sole output lock; workers own disjoint seed/fold/inner paths.
After all workers complete, original run performs checked skips, selection/refit.
"""
import os,sys,concurrent.futures,multiprocessing,time
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1]
STAGE=PACKAGE.parents[2]
OUT=STAGE/'runs/fd004_cnn4'
sys.path.insert(0,str(STAGE/'scripts/fd004'))
from attention_experiment import modules, verify
_,e=modules(PACKAGE.name)
from report import report

def worker(job):
    seed,fold,inner=job;device=e.configure('cpu')
    raw,x,meta,_=e.load_data();xx,sc=e.scale(raw,x,inner['training_engines'])
    logdir=OUT/'worker_logs';logdir.mkdir(exist_ok=True)
    log=logdir/f"seed_{seed}_outer_{fold}_inner_{inner['fold']}.log"
    with log.open('a',buffering=1) as handle:
        sys.stdout=sys.stderr=handle
        for c in e.CANDIDATES:
            path=e.base(OUT,seed,fold,c)/f"inner_{inner['fold']}"
            if (path/'failure.json').exists():
                fail=e.json.loads((path/'failure.json').read_text())
                for name,h in fail['files'].items():assert e.digest(path/name)==h
                continue
            e.save(path/'scaler.json',sc)
            try:e.fit(c,seed,xx,meta,inner['training_engines'],inner['validation_engines'],path,device)
            except ValueError as exc:
                if str(exc) not in e.NUMERICAL:raise
                e.save(path/'failure.json',dict(reason=str(exc),candidate=c,
                    files={v.name:e.digest(v) for v in path.iterdir() if v.is_file() and not v.name.endswith('.tmp')}))
    sys.stdout=sys.__stdout__;sys.stderr=sys.__stderr__
    return seed,fold,inner['fold']

def main():
    d=e.configure('cpu');_,_,_,folds=e.setup(OUT,d)
    pre=e.json.loads((OUT/'preflight.json').read_text());assert pre['passed'] and pre['package_sha256']==e.validate_package() and pre['environment']==e.environment(d)
    jobs=[(seed,f['fold'],i) for seed in e.SEEDS for f in folds['folds'] for i in f['inner_folds']]
    with e.RunLock(OUT) as lock:
        e.save(OUT/'execution_strategy.json',dict(workers=2,threads_per_worker=2,unit='independent seed/outer/inner split',training_functions_unchanged=True))
        with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),max_tasks_per_child=1) as pool:
            tasks=[pool.submit(worker,j) for j in jobs];done=0
            for future in concurrent.futures.as_completed(tasks):
                job=future.result();done+=1
                lock.ping(f'parallel inner groups {done}/{len(jobs)}')
                e.save(OUT/'parallel_progress.json',dict(completed_groups=done,total_groups=len(jobs),last_group=job,updated_unix=time.time()))
                print(f'INNER GROUP {done}/{len(jobs)} completed: {job}',flush=True)
        print('All inner groups complete; original checked selection/refit pipeline begins',flush=True)
        e.run(OUT,d,lock)
        verify(PACKAGE.name, OUT, e)
        # The report reads the same verified audit as the standard CNN run.
        audit = OUT / 'repository_audit' / 'verification.json'
        e.save(OUT / 'verification.json', e.json.loads(audit.read_bytes()))
        report(OUT)
        e.save(OUT/'progress.json',dict(stage='complete',updated_unix=time.time()))
        print('FULL TRAINING, VERIFICATION, REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
