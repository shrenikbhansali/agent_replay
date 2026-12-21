"""401. Each choice is made in a process separate from its verification and evaluation."""
from pathlib import Path
import subprocess,sys,hashlib
def run(s,v,*keys):
    assert s in ('1','7')and v in ('D','M')
    src=Path(__file__).resolve().parent
    for k in keys:
        assert k in ('3731','3732','3733')
        for job in ('control401','grade401'):
            p=src/(job+'.py')
            print('step',job,s,v,k,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
            subprocess.run([sys.executable,str(p),s,v,k],check=True)
        print('verified',s,v,k,flush=True)
if __name__=='__main__':run(*sys.argv[1:])

