"""Extend the frozen 121 allocation ledger, charging all completed and failed work."""
import csv,subprocess,re
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
CAP=164*3600
STOP=datetime(2026,12,16,11,30,tzinfo=timezone.utc)
def snapshot(save=True,verbose=False):
    with (ROOT/'results/allocations_121.csv').open()as f:old=list(csv.DictReader(f))
    assert len(old)==1729 and sum(int(r['gpu_sec'])for r in old)==247234
    logs=ROOT/'logs'
    files={k[1]:p for p in logs.glob('*-*.log') if(k:=re.search(r'-(\d+)\.log$',p.name))}
    ids=set(files)
    for f in logs.glob('*ids.txt'):
        ids.update(x.strip()for x in f.read_text().splitlines()if x.strip().isdecimal())
    ids=sorted(ids-{r['JobIDRaw']for r in old})
    out=[]
    cols=list(old[0])
    live=[]
    reserve=0
    for j in range(0,len(ids),500):
        v=ids[j:j+500]
        tab=subprocess.check_output(['sacct','-X','--parsable2','-j',','.join(v),'-o',','.join(cols[:11])],text=True)
        rows=list(csv.DictReader(tab.splitlines(),delimiter='|'))
        assert len(rows)==len(v) and sorted(r['JobIDRaw']for r in rows)==v,(len(v),len(rows),set(v)-set(r['JobIDRaw']for r in rows))
        for r in rows:
            jid=r['JobIDRaw']
            d=dict(x.split('=')for x in r['AllocTRES'].split(',')if x)
            req=dict(x.split('=')for x in r['ReqTRES'].split(',')if x)
            path=files.get(jid)
            r['log']=str(path.relative_to(ROOT))if path else ''
            txt=''
            if path:
                with open(path,errors='replace')as f:txt=f.read(10000)
            r['invocation']=next((x for x in txt.splitlines()if x.startswith('python3 ')and'src/'in x),'')
            r['GPU']=next((k[9:] for k in [*d,*req]if k.startswith('gres/gpu:')),'')
            ngpu=int(d.get('gres/gpu',req.get('gres/gpu',int(bool(r['GPU'])))))
            r['gpu_sec']=int(r['ElapsedRaw'])*ngpu
            if ngpu and r['State'] in ('RUNNING','PENDING','CONFIGURING','COMPLETING','REQUEUED','SUSPENDED'):
                live.append(jid)
                h,m,s=map(int,r['Timelimit'].split(':'))
                reserve+=max(0,(h*3600+m*60+s)*ngpu-r['gpu_sec'])
            out.append(r)
    if save:
        for name,values in [('cl/allocations',out),('allocations',old+out)]:
            with open(ROOT/('results/'+name+'.csv'),'w') as f:
                w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(values)
    used=247234+sum(r['gpu_sec']for r in out)
    if verbose:
        print('CL jobs',len(out),dict(Counter(r['State']for r in out)), 'gpu-sec', {s:sum(r['gpu_sec']for r in out if r['GPU']==s) for s in ('h100','h200')})
        print('GPUh new %.4f cumulative %.4f including residual reservations %.4f'%(float(used-247234)/3600,used/3600,(used+reserve)/3600),'active',live)
    assert used+reserve<=CAP
    return used+reserve,live
if __name__=='__main__':snapshot(verbose=True)

