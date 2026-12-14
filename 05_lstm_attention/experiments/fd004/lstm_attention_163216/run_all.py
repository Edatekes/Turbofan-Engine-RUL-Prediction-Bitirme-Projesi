import sys
import subprocess,concurrent.futures,json,time
from pathlib import Path
r=Path(__file__).resolve().parents[3];root=r/'experiments/fd004/lstm_attention_163216';out=r/'runs/fd004/lstm_attention_163216';out.mkdir(parents=True,exist_ok=True)
def run(p):
 dest=out/p.name;dest.mkdir(exist_ok=True)
 with (out/(p.name+'.log')).open('a',buffering=1) as log:
  for action in ['preflight','run']:
   result=subprocess.run([sys.executable,'-u',str(p/'scripts/pipeline.py'),action,'--out',str(dest)],cwd=r,stdout=log,stderr=subprocess.STDOUT)
   if result.returncode:return {'model':p.name,'action':action,'exit':result.returncode}
 return {'model':p.name,'exit':0}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 for status in ex.map(run,sorted(p for p in root.iterdir() if (p/"scripts/pipeline.py").is_file())):
  print(json.dumps(status),flush=True)
  (out/(status['model']+'_status.json')).write_text(json.dumps(status))
  if status['exit']!=0:raise RuntimeError(status)

subprocess.run([sys.executable,str(root/"report_comparison.py"),"--out",str(out)],cwd=r,check=True)
