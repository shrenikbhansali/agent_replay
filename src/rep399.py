"""399. Freeze and grade follow-up learners in four standalone processes."""
from pathlib import Path
import subprocess,sys,hashlib
def run(s,v,k):
    assert s in ('1','7')and v in ('D','M')and k in ('3732','3733')
    src=Path(__file__).resolve().parent
    for job in ('edits396','grade396','quality398','gategrade'):
        p=src/(job+'.py')
        print('step',job,s,v,k,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
        subprocess.run([sys.executable,str(p),s,v,k],check=True)
    print('verified',s,v,k,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
