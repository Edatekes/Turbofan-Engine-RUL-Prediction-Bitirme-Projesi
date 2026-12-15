"""Use unbuffered python (-u). All output is mirrored to persistent pipeline.log."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/lstm-exp01-mpl')
import argparse, sys, traceback, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
from preflight import preflight
from verify import verify
from report import report
from test_inference import test_inference

class Tee:
    def __init__(self,console,file):self.console=console;self.file=file
    def write(self,s):self.console.write(s);self.console.flush();self.file.write(s);self.file.flush()
    def flush(self):self.console.flush();self.file.flush()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run','verify','report','status','unlock','export','final-test'])
    p.add_argument('--out',required=True);p.add_argument('--confirm-old-runtime-stopped',action='store_true')
    p.add_argument('--rebuild-notebook', action='store_true')
    args=p.parse_args()
    if args.rebuild_notebook and args.action != 'report':
        p.error('--rebuild-notebook yalnız report ile kullanılabilir.')
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.action=='status':
        for f in ['progress.json','.run_lock/owner.json','training_complete.json','verification.json']:
            if (out/f).exists():print(f, (out/f).read_text())
        print('Completed inner:',len(list(out.glob('seed_*/fold_*/*/inner_*/result.json'))),'/600')
        print('Completed refits:',len(list(out.glob('seed_*/fold_*/*/refit/result.json'))),'/25')
        for pth in out.glob('seed_*/fold_*/*/*/resume.pt'):
            print('Partial checkpoint:',pth)
        return
    if args.action=='unlock':
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        from rul_runtime import unlock_run
        unlock_run(out, args.confirm_old_runtime_stopped)
        print("Kilit kontrolü tamamlandı.")
        return
    if args.action=='export':
        with RunLock(out):
            dest=out.parent/(out.name+'_results.zip')
            with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
                for f in out.rglob('*'):
                    if f.is_file() and '.run_lock' not in f.parts and not f.name.endswith('.tmp'):
                        z.write(f,Path(out.name)/f.relative_to(out))
            print(f'ZIP: {dest}')
        return
    device=configure('cpu')
    with RunLock(out) as lock, (out/'pipeline.log').open('a',buffering=1) as log:
        stdout,stderr=sys.stdout,sys.stderr;sys.stdout=Tee(stdout,log);sys.stderr=Tee(stderr,log)
        try:
            print(f'\n{args.action.upper()} started UTC {time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}',flush=True)
            if args.action=='preflight':preflight(out,device)
            elif args.action=='run':
                run(out,device,lock);lock.ping('verification');verify(out,device);lock.ping('report');report(out)
                save(out/'progress.json',dict(stage='complete',updated_unix=time.time()))
            elif args.action=='final-test':test_inference(out,device,lock)
            elif args.action=='verify':verify(out,device)
            elif args.action=='report':report(out, rebuild_notebook=args.rebuild_notebook)
        except BaseException:
            traceback.print_exc();raise
        finally:sys.stdout,sys.stderr=stdout,stderr
if __name__=='__main__':main()
