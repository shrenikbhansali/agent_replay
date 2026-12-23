"""Offline read-only accounting for finite ax batches and their auxiliary jobs."""
import json,subprocess,re,sys
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def jobs():
    entries={}
    for f in sorted((root/'logs/checkin1').glob('ax[0-9][0-9][0-9]/receipts.jsonl')):
        req=None
        for line in f.read_text().splitlines():
            x=json.loads(line)
            if 'request'in x:req=x['request']
            if 'accepted'in x:
                assert req is not None
                entries[str(x['accepted'])]=next(k.split('=',1)[1]for k in req if k.startswith('--job-name='))
    for f in sorted((root/'logs').glob('ax*.log')):
        match=re.fullmatch(r'(.+)-(\d+)\.log',f.name)
        if match:entries[match[2]]=match[1]
    for f in sorted((root/'logs').glob('ax-order-*.jsonl')):
        for line in f.read_text().splitlines():
            x=json.loads(line)
            if 'job'in x:entries.setdefault(x['job'],f.stem)
    return entries
def accounting():
    tracked=jobs();assert tracked
    out=subprocess.check_output(['sacct','-nXP','-j',','.join(tracked),'-o','JobIDRaw,JobName%100,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    items={}
    for line in out.splitlines():
        j,name,state,code,elapsed,tres=line.split('|')
        assert name.startswith(('ax','ci1-ax'))
        units=dict(z.split('=',1)for z in tres.split(',')if '='in z)
        items[j]=dict(name=name,state=state,code=code,sec=int(elapsed),gpu=int(units.get('gres/gpu','0')))
    return items
if __name__=='__main__':
    items=accounting()
    print(len(items),dict(Counter(x['state']for x in items.values())))
    print('elapsed GPU hours',round(sum(x['gpu']*x['sec']for x in items.values())/3600,3))
    for j,x in sorted(items.items()):
        if x['state']=='COMPLETED':continue
        if x['state']in ('RUNNING','PENDING')and '--live'not in sys.argv:continue
        print(j,x['state'],x['sec'],x['name'])
    if '--json'in sys.argv:print(json.dumps(items))
