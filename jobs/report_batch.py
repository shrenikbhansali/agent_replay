"""One-time CPU validation with explicit dependencies on the selected submitted runs."""
import re,subprocess,sys,shlex
from cl_batch import ROOT
def report(tag,minutes,pattern,cmd):
    path=ROOT/'logs'/f'cl_{tag}_eval_ids.txt'
    assert re.fullmatch(r'[a-zA-Z0-9]+',tag)
    assert not path.exists()and 0<minutes<=30 and cmd[0].startswith('src/')
    queue=set(subprocess.check_output(['squeue','-h','-u','sbhansali8','-o','%i'],text=True).split())
    allruns={l.split()[0]for f in ROOT.glob('logs/cl_*_commands.txt')for l in f.read_text().splitlines()
          if l and 'jobs/run.sh 'in l and re.search(pattern,l.split('jobs/run.sh ')[-1])}
    dep=sorted(queue&allruns)
    print(tag,len(queue),'selected',len(allruns),'pending',len(dep),flush=True)
    if len(queue)>=49:return
    assert allruns
    front=['sbatch','--parsable',f'--job-name=ed-{tag}',f'--time=00:{minutes:02}:00']
    if dep:front+=['--dependency=afterok:'+':'.join(dep),'--kill-on-invalid-dep=yes']
    full=front+['jobs/cpu.sh',*cmd]
    with open(ROOT/'logs/cl_eval_commands.txt','a')as f:print(shlex.join(full),file=f,flush=True)
    jid=subprocess.check_output(full,text=True).strip()
    assert jid.isdecimal()
    path.write_text(jid+'\n');print(jid,flush=True)
if __name__=='__main__':report(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
