"""Match the originally specified 24-layout quota before any training."""
from cl_ground import *
import subprocess,sys
def main(action):
    step='cl_ground_prep.py' if action=='prep'else 'cl_ground_check.py'
    for part in ('source','test'):
        subprocess.run([sys.executable,str(ROOT/'src'/step),part],check=True)
    if action=='verify':
        old=DIR.with_name('ground_layout')
        assert sha(old/'truth.json.gz')==sha(DIR/'truth.json.gz')
        for s in SEEDS:
            for p in (old/str(s)).glob('*.gz'):
                nxt=DIR/str(s)/p.name
                if p.stem.split('.')[0]in ('held','dolphin'):
                    first=get(p);last=get(nxt)
                    assert len(first)==len(last)
                    for a,b in zip(first,last):
                        assert a[1:6]==b[1:6]
                        for la,lb in zip(a[0].splitlines(),b[0].splitlines()):
                            if la.startswith('['):assert la[3:]==lb[3:]
                            else:assert la==lb
                else:assert sha(p)==sha(nxt)
        print('verified only held-out letter layouts changed',sha(CHECK))
if __name__=='__main__':main(sys.argv[1])
