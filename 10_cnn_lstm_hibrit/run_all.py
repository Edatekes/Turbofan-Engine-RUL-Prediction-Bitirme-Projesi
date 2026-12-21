"""Run two independent approved FD001 experiments, one CPU thread each."""
from pathlib import Path
import subprocess,sys,os,json,time
ROOT=Path(__file__).resolve().parent
names=['01_sirali','02_paralel']
def worker(name):
    if name not in names: raise SystemExit(f"Unknown experiment: {name}")
    p=ROOT/'fd001'/name
    env=dict(os.environ,MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/hybrid4-'+name,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    for action in ['preflight','run','final-test']:
        subprocess.run([sys.executable,str(p/'scripts/pipeline.py'),action,'--out',str(p/'results')],check=True,env=env)
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        jobs=[]
        for n in names:
            log=(ROOT/'fd001'/n/'runner.log').open('a',buffering=1)
            proc=subprocess.Popen([sys.executable,'-u',__file__,n],stdout=log,stderr=subprocess.STDOUT)
            jobs.append((n,proc,log))
        status={}
        for n,proc,log in jobs:status[n]=proc.wait();log.close()
        (ROOT/'run_status.json').write_text(json.dumps(status,indent=2))
        if any(status.values()):raise SystemExit('One or more experiments failed; inspect per-experiment runner.log')
