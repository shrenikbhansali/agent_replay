"""Check the revised train archive in independently reset environments."""
from pathlib import Path
import apps1177 as e
import program1178 as lang
from apps1177 import a,ROOT
OUT=ROOT/'results/program/1178'
PLAN=ROOT/'notes/1178_pre.md'
def pins():
    return {str(f.relative_to(ROOT)):a.digest(f)for f in [
        Path(__file__),Path(e.__file__),Path(a.__file__),Path(lang.__file__),Path(lang.base.__file__),
        PLAN,ROOT/'jobs/apps1178.sh',a.base/'SHA256SUMS']}
if __name__=='__main__':
    e.OUT=OUT;e.pins=pins;e.lang=lang
    e.run()
