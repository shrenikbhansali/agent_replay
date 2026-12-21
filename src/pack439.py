"""Validate, fit, then grade in separate processes."""
import sys,subprocess
from pathlib import Path
if __name__=='__main__':
    for p in ('check439','panel439','grade439'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(p+'.py')),*sys.argv[1:]],check=True)
