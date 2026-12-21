"""420. Separate processes for public generation replay, decision freeze and grading."""
from pathlib import Path
import sys,subprocess
if __name__=='__main__':
    for p in ('check420','rule420','score420'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(p+'.py')),*sys.argv[1:]],check=True)
