"""Bill every allocation found in the project logs, including failed retries."""
import csv
import re
from pathlib import Path
import subprocess
import sys
from collections import Counter
import os
ROOT=Path(__file__).resolve().parents[1]
def snapshot():
    ids={m[1] for path in (ROOT/'logs').glob('*-*.log') if (m:=re.search(r'-(\d+)\.log$',path.name))}
    for path in (ROOT/'logs').glob('*ids.txt'):
        ids.update(q.strip() for q in path.read_text().splitlines() if q.strip().isdecimal())
    ids=sorted(ids)
    arg='JobIDRaw,JobName,State,Start,End,ElapsedRaw,AllocTRES,ReqTRES,NodeList,ExitCode,TimeLimit'
    body=subprocess.check_output(['sacct','-X','--parsable2','-j',','.join(ids),'-o',arg],text=True)
    rows=list(csv.DictReader(body.splitlines(),delimiter='|'))
    assert len(rows)==len(ids),(len(rows),len(ids),set(ids)-{r['JobIDRaw'] for r in rows})
    assert len(set(r['JobIDRaw'] for r in rows))==len(ids)
    totals=Counter()
    states=Counter()
    reserved=0
    for r in rows:
        alloc=dict(x.split('=') for x in r['AllocTRES'].split(',') if x)
        local=list((ROOT/'logs').glob('*-'+r['JobIDRaw']+'.log'))
        txt=local[0].read_text(errors='replace') if local else ''
        gpu=next((k[9:] for k in alloc if k.startswith('gres/gpu:')),'')
        if not gpu and 'NVIDIA H100' in txt:gpu='h100'
        if not gpu and 'NVIDIA H200' in txt:gpu='h200'
        r['GPU']=gpu
        r['log']=str(local[0].relative_to(ROOT)) if local else ''
        r['gpu_sec']=int(r['ElapsedRaw'])*int(alloc.get('gres/gpu',int(bool(gpu))))
        if r['State'] in ('PENDING','RUNNING','COMPLETING'):
            h,m,s=map(int,r['Timelimit'].split(':'))
            req=dict(x.split('=') for x in r['ReqTRES'].split(',') if x)
            reserved+=max(0,(3600*h+60*m+s)*int(req.get('gres/gpu',int(bool(gpu))))-r['gpu_sec'])
        totals[gpu]+=r['gpu_sec']
        states[r['State']]+=1
        calls=[v for v in txt.splitlines() if v.startswith('python3 ') and 'src/' in v]
        r['invocation']=calls[0] if calls else ''
    with (ROOT/'results/allocations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('jobs',len(ids),dict(states),'seconds',dict(totals))
    hours=sum(totals.values())/3600
    print('allocated GPU hours',round(hours,4),'incl current residual reservations',round(hours+reserved/3600,4),'out of 72')
    assert hours+reserved/3600<72
if __name__=='__main__':snapshot()
