"""413. Run independent generation verification, freeze the selector, then run a separate private grade."""
import subprocess,sys
from pathlib import Path
def run(s,k):
    assert s=='13' and k in ('4131','4132','4133')
    for prog in ('check413','panel413','grade413'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(prog+'.py')),*([k] if prog=='check413' else [s,k])],check=True)
if __name__=='__main__':run(*sys.argv[1:])
