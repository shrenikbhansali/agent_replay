"""Public checks and policy registration. No access to failed identities or pending cases."""
import sys,subprocess
from pathlib import Path
if __name__=='__main__':
    for p in ('check432','rule432'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(p+'.py')),*sys.argv[1:]],check=True)

