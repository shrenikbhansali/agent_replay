"""Public validation and freeze. No grader import or hidden outcomes."""
import sys,subprocess
from pathlib import Path
if __name__=='__main__':
    for p in ('check423','rule423'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(p+'.py')),*sys.argv[1:]],check=True)

