"""364. Re-execute new actions and the single previous commitment. Export public equality and training bits."""
import agent_signals
from refreshcheck import trusted,name as verified,ROOT,D,read,write,sha,SEED,TASKS,BANK,get,PROMPTS
from schoolcheck import verified_archive
from schoolscore import execute,partition
from querystats import rows
from pathlib import Path
import sys,os,collections,time,json,numpy as np
VER=('base','adapt')
ALL='DGMX'
KEYS=[v+k for v in VER for k in ALL]
def datafile(s):return D/f'acts_{s}.json'
def fingerprints(s):return D/f'sealed_{s}.json'
def source(s):
    return [verified(s,k)for k in VER]+[TASKS,BANK,ROOT/'notes'/'364_tests_pre.md']+[
         ROOT/'src'/a for a in ('renew.py','refreshcheck.py','schoolscore.py','schoolcheck.py','draftexec.py','sql_guard.py')]
def observed(s):
    d=read(datafile(s));assert d['files']=={p.name:sha(p)for p in source(s)}
    return d
def record(s):
    before=time.monotonic()
    panel={v:trusted(s,v)for v in VER}
    w,x,o=verified_archive('7',4)
    a=get(TASKS);cal=a['probe'];dev=a['dev']
    assert cal==w['stream'][a['cut']:]and dev==w['dev']
    old=rows('7',4,('main',))['B']
    act=old['stream'][a['cut']:];reward=old['bits'][a['cut']:]
    assert len(cal)==len(act)==len(reward) and set(reward)=={0,1}
    original={u:x[w['work'][u]['actions'][j]]['sql'] if j>=0 else None for u,j in zip(cal,act)}
    assert all((j>=0 and o[u]['meta'][j][0]=='ok')or(j<0 and not y)for u,j,y in zip(cal,act,reward))
    queries={v+k:{u:z['sql']for u,z in panel[v]['records'][k].items()}for v in VER for k in ALL}
    queries['old']={**original,**{u:None for u in dev}}
    assert list(queries)==KEYS+['old']
    runs,n=execute(dict(w,dev=cal+dev),queries)
    print('checked executions',s,len(runs),n,round(time.monotonic()-before,1),flush=True)
    records={};stored={}
    for u in cal+dev:
        info,signatures=zip(*(runs[u][k]for k in queries))
        records[u]=dict(meta=info,eq=partition(signatures))
        stored[u]=signatures
    assert all((act[i]>=0)==(records[u]['meta'][-1][0]=='ok')for i,u in enumerate(cal))
    assert all(records[u]['eq'][0][-1]==-1 for u in dev)
    hashes={p.name:sha(p)for p in source(s)}
    result=dict(files=hashes,collector='7_4_B',probe=cal,dev=dev,old=act,y=reward,keys=KEYS,calls=n,obs=records)
    small=dict(files=hashes,signatures=stored)
    p=datafile(s);f=fingerprints(s)
    assert not p.exists()and not f.exists()
    print('frozen',s,write(p,result),write(f,small))
if __name__=='__main__':record(sys.argv[1])
