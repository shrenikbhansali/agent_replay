"""Submit only specified finite batches with per-lane Slurm dependencies. No recurring job."""
import argparse,os,sys,shlex,subprocess,json
from datetime import datetime,timezone,timedelta
sys.path.insert(0,'src')
from cl_usage import CAP,STOP,snapshot,ROOT
SLOW=['018-2','017-30','010-25','010-10']
def placement(job):
    name,gpu,cap,script=job
    if datetime.now(timezone.utc)<datetime(2026,12,16,11,55,tzinfo=timezone.utc):
        large='olmo7' in script
        if 'cl_notes_train.py' in script:cap=min(cap,14 if large else 9)
        elif 'cl_full_train.py' in script or 'cl_sourcekey_train.py' in script:cap=min(cap,17 if large else 10)
        elif 'cl_speak_eval.py' in script:cap=min(cap,17 if large else 10)
        elif 'cl_ground_train.py' in script:cap=min(cap,18 if large else 11)
    return name,gpu,cap,script
def submit(tag,calls,slots=None,extra=()):
    assert calls and all(1<=cap<=55 and gpu in ('h100','h200')and script.startswith('src/')and(ROOT/script.split()[0]).is_file()for name,gpu,cap,script in calls)
    calls=[placement(j) for j in calls]
    billed,live=snapshot(verbose=True,incremental=True)
    assert len(live)+len(calls)<=46
    assert CAP>=billed+sum(j[2]*60 for j in calls)+60
    # Count terminal jobs, not each serialized descendant as an independent device.
    # Each dependent can run only after its predecessor terminates. Unlinked jobs reserve one unit.
    parents={}
    for f in (ROOT/'logs').glob('cl_*_commands.txt'):
        for line in f.read_text().splitlines():
            fields=shlex.split(line)
            if not fields or fields[0]not in live:continue
            a=next((v.split(':')[-1]for v in fields if v.startswith('--dependency=afterany:')),None)
            if a in live:parents[fields[0]]=a
    tails=sorted(set(live)-set(parents.values()))
    assert len(tails)<=8 and len(set(parents.values()))==len(parents)
    lane=list(slots if slots is not None else ['free']*(8-len(tails)))
    assert 1<=len(lane)<=8 and len(tails)+lane.count('free')<=8
    heads=[str(h)for h in lane if h!='free']
    assert len(set(heads))==len(heads)and all(h in tails for h in heads)
    print('active GPU lanes',tails,'new/dependent',lane)
    assert datetime.now(timezone.utc)+timedelta(minutes=55*(int(bool(heads))+1)+sum(sorted([v[2]for v in calls],reverse=True)[:(len(calls)-1)//len(lane)]))<STOP
    logs=ROOT/('logs/cl_'+tag)
    rem=int((STOP-datetime.now(timezone.utc)).total_seconds())
    print('upper bound %.4f GPUh'%((billed+sum(j[2]*60 for j in calls))/3600))
    with open(str(logs)+'_ids.txt','x') as ids,open(str(logs)+'_commands.txt','x')as commands:
        for i,(name,gpu,cap,script)in enumerate(calls):
            k=i%len(lane)
            dep=['--dependency=afterany:'+str(lane[k])]if lane[k]!='free'else []
            cmd=['sbatch','--parsable','--job-name=ed-'+name,'--gres=gpu:'+gpu+':1','--time=00:%02d:00'%cap,
             '--deadline='+STOP.astimezone().strftime('%Y-%m-%dT%H:%M:%S'),
             '--exclude='+','.join('atl1-1-03-'+v+'-0'for v in SLOW+list(extra)),*dep,'jobs/run.sh',*shlex.split(script)]
            out=subprocess.check_output(cmd,text=True).strip()
            assert out.isdecimal()
            print(out,file=ids,flush=True)
            print(out,shlex.join(cmd),file=commands,flush=True)
            lane[k]=out
            print(out,name,gpu,cap,dep,flush=True)
    print('lane',lane)
if __name__=='__main__':
    # The JSON input is generated locally. Each row is job name, GPU type, minute cap, script and args string.
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--slots',nargs='+')
    p.add_argument('--exclude',nargs='*',default=[])
    args=p.parse_args()
    calls=json.load(sys.stdin)
    submit(args.tag,calls,args.slots,args.exclude)

