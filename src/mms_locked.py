"""Run only the prescribed 289 evaluator once all forecasts and the registered ingredients are present."""
from pathlib import Path
import subprocess
from mms_replay import ROOT,OUT,suite,version
def check():
    subprocess.run(['sha256sum','--quiet','--check','logs/mms289_lock.sha256'],cwd=ROOT,check=True)
    issued=[OUT/(version(q)+'_sealed.json')for m in '17'for q in suite(m)]
    assert len(set(issued))==12 and all(p.is_file()for p in issued)
    print('289 verified lock, all twelve forecasts sealed',flush=True)
    from mms_grade import main
    main('17')
if __name__=='__main__':check()

