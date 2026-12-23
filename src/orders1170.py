"""Recover full public WebShop sessions from the 1156 actions, checking all state hashes."""
import sqlite3,gzip,sys,json,os,collections
import purchase1159 as p
from purchase1159 import sh,read,hx,sha,put,ROOT,Path
from shop1156 import w
OUT=ROOT/'results/program/1170'
PLAN=ROOT/'notes/1170_pre.md'
GROUPS=('bank','development')
def pins():
    return {**sh.pins(),**{str(u.relative_to(ROOT)):sha(u)for u in [
        Path(__file__),PLAN,Path(p.__file__),*[p.path(k)/'checked.json'for k in GROUPS]]}}
def teachers():
    data=[]
    for k in GROUPS:
        wins=[r for r in p.records(k) if r['same']and r['reward']==1]
        assert len(wins)==162
        for r in wins:
            assert r['cmds'][-1]=='click[buy now]'and r['short_reward']==1 and r['back']
            data.append(r)
    assert len({r['id']for r in data})==324
    assert not {r['id']for r in data}&set(sh.split('probe'))
    return data
def restore(env,part):
    first=env.start([x['id']for x in part]);views=[[v]for v in first]
    for j in range(max(len(r['cmds'])for r in part)):
        cmds={i:r['cmds'][j]for i,r in enumerate(part)if j<len(r['cmds'])}
        for i,v in env.step(cmds).items():views[i].append(v)
    return [dict(id=r['id'],goal=r['goal'],cmds=r['cmds'],views=seq)for r,seq in zip(part,views,strict=True)]
def verify(rows,src):
    counts=collections.Counter()
    for z,r in zip(rows,src,strict=True):
        assert (z['id'],z['goal'],z['cmds'])==(r['id'],r['goal'],r['cmds'])
        seq=z['views'];assert [hx(v)for v in seq]==r['states']
        assert len(seq)==len(z['cmds'])+1 and seq[-1][2:]==[1.,True]
        assert all(v[2:]==[0.,False]for v in seq[:-1])
        for cmd,(obs,menu,_,_)in zip(z['cmds'],seq[:-1],strict=True):
            if cmd.startswith('search['):
                assert menu['has_search_bar']
                counts['search']+=1
            else:
                assert cmd.startswith('click[')and cmd.endswith(']')and cmd[6:-1]in menu['clickables']
                role='return'if cmd=='click[< prev]'else ('buy'if cmd=='click[buy now]'else
                        ('option'if 'buy now'in menu['clickables']else'listing'))
                counts[role]+=1
    return dict(tasks=len(rows),actions=sum(counts.values()),roles=dict(counts))
def get(job):
    path=OUT/job;rec=read(path/'checked.json')
    assert rec['job']==job and rec['pins']==pins()and rec['digest']==sha(path/'sessions.jsonl.gz')
    with gzip.open(path/'sessions.jsonl.gz','rt')as f:rows=[json.loads(x)for x in f]
    assert verify(rows,teachers())==rec['stats']
    return rows
def run():
    job=os.environ['SLURM_JOB_ID'];path=OUT/job;path.mkdir(parents=True)
    src=teachers();data=[]
    with w.shop()as env,gzip.open(path/'sessions.jsonl.gz','xt',compresslevel=3)as f:
        for i in range(0,len(src),36):
            part=src[i:i+36]
            rr=restore(env,part);info=verify(rr,part)
            for z in rr:print(json.dumps(z,separators=(',',':')),file=f)
            data.extend(rr)
            print(i,info,flush=True)
    counts=verify(data,src)
    assert env.summary==dict(n=counts['tasks'],settled=counts['tasks'],actions=counts['actions'])
    put(path/'checked.json',dict(job=job,stats=counts,pins=pins(),digest=sha(path/'sessions.jsonl.gz')))
    assert get(job)==data
    print(counts)
if __name__=='__main__':run()
