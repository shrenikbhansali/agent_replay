"""Reuse a single CPU reservation for sequential, independent live simulation checks."""
from pathlib import Path
import subprocess,sys,os,time
NAMES={'536':'read536','540':'cover540','544':'operate544'}
def run(spec):
    study,*args=spec.split(':')
    assert len(args)==7 and study in NAMES
    script=Path(__file__).parent/(NAMES[study]+'.py')
    print('verification',spec,flush=True)
    subprocess.run([sys.executable,str(script),'grade',*args],check=True)
if __name__=='__main__':
    os.umask(0o077)
    assert 1<=len(sys.argv[1:])<=6 and len(set(sys.argv))==len(sys.argv)
    for spec in sys.argv[1:]:run(spec)
