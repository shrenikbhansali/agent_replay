"""Two processes per frozen predecessor. Generate and commit before any scoring."""
from pathlib import Path
import subprocess,sys
def repeat(s,k):
    for p in ('follow410','judge410'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(p+'.py')),s,k],check=True)
    print('verified',s,k,flush=True)
if __name__=='__main__':repeat(*sys.argv[1:])

