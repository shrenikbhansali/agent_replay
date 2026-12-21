"""390. Run independent generation verification, freeze the selector, then run a separate private grade."""
import subprocess,sys
from pathlib import Path
def run(s,k):
    assert s in ('1','7')and k in ('3732','3733')
    for prog in ('morecheck','morepanel','moregrade'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(prog+'.py')),s,k],check=True)
if __name__=='__main__':run(*sys.argv[1:])
