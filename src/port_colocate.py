"""Run a specified 299 job while independently checking an earlier trace on the same processor family."""
import os,sys,hashlib,subprocess
from pathlib import Path
if __name__=='__main__':
    audit,job=sys.argv[1],sys.argv[2:]
    assert len(audit.split(','))==7 and job[0]=='7'
    print('processor',next(x.strip()for x in Path('/proc/cpuinfo').read_text().splitlines()if x.startswith('model name')))
    print('training source sha',hashlib.sha256(Path('src/port_loop.py').read_bytes()).hexdigest(),flush=True)
    # Data and predictions are separate. A child's grade has no connection to the learner's inputs.
    log=Path('logs')/('processor_check_'+os.environ['SLURM_JOB_ID']+'.log')
    with log.open('xb')as out:
        check=subprocess.Popen([sys.executable,'src/port_batch.py',audit],stdout=out,stderr=subprocess.STDOUT,
            env=dict(os.environ,OPENBLAS_VERBOSE='2',CUDA_VISIBLE_DEVICES=''))
        run=subprocess.run([sys.executable,'src/port_loop.py',*job])
        status=check.wait()
    print('grade exit',status,'see',str(log),'trainer exit',run.returncode,flush=True)
    sys.exit(run.returncode)

