import argparse,sys,json,subprocess,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from engine import CFG,chain,sha,save
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=CFG['methods']);ap.add_argument('--fold',type=int);ap.add_argument('--seed',type=int);ap.add_argument('--inner',type=int);a=ap.parse_args()
 manifest={p.relative_to(ROOT).as_posix():sha(p) for p in [*sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'config').glob('*.json'))]}
 manifest['../girdiler.py']=sha(ROOT.parent/'girdiler.py')
 from girdiler import source_hashes
 manifest.update(source_hashes(ROOT))
 path=ROOT/'run_manifest.json'
 if path.exists():assert json.loads(path.read_text())==manifest,'Source/protocol changed: preserve old results; do not resume mismatched code.'
 else:save(path,manifest)
 if a.method:chain(a.method,a.fold,a.seed,a.inner)
 else:
  def work(job):
   method,fold,seed=job
   for inner in [1,2,3,0]:
    log=ROOT/'logs'/f'{method}_fold{fold}_seed{seed}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a',buffering=1) as f:subprocess.run([sys.executable,'-u',str(__file__),'--method',method,'--fold',str(fold),'--seed',str(seed),'--inner',str(inner)],stdout=f,stderr=subprocess.STDOUT,check=True)
   print('DONE',method,fold,seed,flush=True)
  # Keep method outputs isolated; complete one method before next.
  for method in CFG['methods']:
   jobs=[(method,f,s) for f in range(1,6) for s in CFG['seeds']]
   with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(work,jobs))
  save(ROOT/'training_complete.json',dict(passed=True,methods=3,chains=300,new_task_trainings=900,reused_task1_checkpoints=100,official_test_used=False))
