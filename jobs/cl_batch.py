"""Select a finite subset of explicitly requested accelerator experiments. No polling."""
import argparse,json,shlex,subprocess,pathlib,sys,collections
from cl_launch import submit,ROOT
def transaction():
    q={v[0]:v[1:]for s in subprocess.check_output(['squeue','-h','-u','sbhansali8','-o','%i %j %M %T %E'],text=True).splitlines()if(v:=s.split())}
    n={l.split()[0]:l.split("jobs/run.sh ")[-1].strip() for f in ROOT.glob('logs/cl_*_commands.txt') for l in open(f) if l.strip() and l.split()[0].isdecimal()}
    p={j:q[j]for j in q if j in n}
    lost=[(j,v)for j,v in q.items()if j not in n and '--gres=gpu' in next((s for s in subprocess.check_output(['scontrol','show','job',j],text=True).splitlines() if 'SubmitLine='in s),'')]
    assert not lost,lost
    parents={j:v[-1].split(':')[-1].split('(')[0] for j,v in p.items()}
    tails=sorted(set(p)-set(parents.values()))
    slots=[]
    for tail in tails:
        u=tail;h=0;names=[]
        while u in p:
            v=p[u];t=v[0][3:];names.append(t)
            cmd=n[u];large='olmo7 'in cmd;mid='smol17 'in cmd;bank=' bank 'in cmd
            if 'cl_calls_train.py' in cmd:cap=252 if large else 105
            elif 'cl_targets_train.py' in cmd:cap=238 if large else 94
            elif 'cl_interface_read' in cmd:cap=2260 if large else 715 if mid else 545
            elif 'cl_reopen' in cmd:cap=780 if large else 258 if mid else 196
            elif 'cl_return_train' in cmd or 'cl_roleplay_train' in cmd or 'cl_orderset_train' in cmd:cap=402 if large else 99
            elif 'cl_contract' in cmd or 'cl_reject' in cmd or 'cl_balance_train' in cmd:cap=470 if large else 120
            elif 'cl_alias_train' in cmd:cap=394 if large else 140 if mid else 112
            elif 'cl_pairtime_train' in cmd:cap=501 if large else 145
            elif 'cl_travel_train' in cmd:cap=366 if large else 151 if mid else 118
            elif 'cl_after_train' in cmd:cap=90
            elif 'cl_directory_train' in cmd:cap=(194 if large else 80)if cmd.endswith('warm')else(453 if large else 161)
            elif 'cl_horizon_train' in cmd:cap=(316 if large else 99)if cmd.endswith('warm')else(560 if large else 150)
            elif 'cl_edition_read' in cmd:cap=61 if large else 28
            elif 'cl_recovery_read' in cmd:cap=476 if large else 167 if mid else 107
            elif 'cl_calendar_train' in cmd:cap=442 if large else 209 if mid else 146
            elif 'cl_online_train' in cmd:cap=164
            elif 'cl_consolidate_train' in cmd:cap=470 if large else 144
            elif 'cl_hits_train' in cmd:cap=60 if cmd.endswith('warm') else 90
            elif 'cl_cube_read' in cmd:cap=390 if large else 148 if mid else 100
            else:cap=420 if large else 165 if mid else 140
            if v[2]=='RUNNING':
                el=sum(int(i)*60**k for k,i in enumerate(v[1].split(':')[::-1]));cap=max(5,cap-el)
            h+=cap;u=parents[u]
            assert len(names)<51
        slots.append([h,tail,'/'.join(reversed(names))])
    slots+=[[0,'free','']for _ in range(8-len(slots))]
    return dict(room=min(49-len(q),46-len(p)),slots=sorted(slots),gpu=len(p),total=len(q)),set(n.values())
def cli():
    ap=argparse.ArgumentParser()
    ap.add_argument('tag',nargs='?')
    ap.add_argument('count',type=int,nargs='?',default=12)
    ap.add_argument('--reserve',type=int,default=0)
    ap.add_argument('--lanes',type=int,default=8)
    a=ap.parse_args()
    q,submitted=transaction()
    print(q,flush=True)
    if not a.tag:return
    data=json.load(sys.stdin)
    pending=[x for x in data if x[-1]not in submitted]
    assert len(set(x[-1]for x in pending))==len(pending)
    batch=pending[:max(0,min(a.count,q['room']-a.reserve))]
    print('requested',len(data),'remaining before',len(pending),'batch',len(batch),'unsubmitted',len(pending)-len(batch),flush=True)
    if not batch:return
    assert all(not x.startswith('runs/')for x in (a.tag,)) and a.tag.isalnum()
    slots=[v[1]for v in q['slots'][:min(a.lanes,len(batch))]]
    submit(a.tag,batch,slots)
if __name__=='__main__':cli()
