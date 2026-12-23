"""Reconstruct successful shopping trajectories from four independently checked agents."""
import sqlite3,json,os,sys,gzip,collections
from pathlib import Path
import buyer1171 as b
import echo1183 as e
from bxproof import ROOT,sha,load,freeze
from buyer1171 import hx,w,sh
OUT=ROOT/'results/program/1191'
PLAN=ROOT/'notes/1191_pre.md'
REF=b.OUT/'first.json'
JOBS={'o37':{'I':'7924876','A':'7924988'},'qwen3':{'I':'7925087','A':'7925150'}}
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in (Path(__file__),PLAN,Path(b.__file__),Path(e.__file__),
             REF,ROOT/'src/orders1170.py',ROOT/'src/bxproof.py',*[b.OUT/j/'checked.json'for v in JOBS.values()for j in v.values()])}
def source(m,arm,view):
    assert view in ('none','cue')
    j=JOBS[m][arm];d=b.OUT/j
    rec=load(REF)['runs'][j];info=load(d/'checked.json')
    assert rec['check']==sha(d/'checked.json')and info['receipt']==sha(d/'complete.json')and info['pins']==b.pins(m)
    assert info['args']==[m,'independent'if arm=='I'else'advised','117101','probe','384']
    dest=d/(view+'.jsonl.gz');assert sha(dest)==info['digests'][dest.name]
    rr=b.readrows(dest);assert b.metrics(rr)==rec['score'][view]
    goals=sh.split('probe');assert list(map(hx,goals))==[r['key']for r in rr]
    return [dict(id=k,goal=goal,cmds=[y['cmd']for y in x['steps']],trace=x['steps'])
            for (k,goal),x in zip(goals.items(),rr,strict=True)if x['reward']==1.]
def validate(row,original):
    assert all(row[k]==original[k]for k in ('id','goal','cmds'))
    views=row['views'];trace=original['trace'];cmds=row['cmds']
    assert 0<len(trace)<=b.CAP and len(views)==len(trace)+1 and views[-1][2:]==[1.,True]
    assert all(t[2:]==[0.,False]for t in views[:-1])
    assert row['legal']==[z['legal']for z in trace]
    assert row['legal'][0]and row['legal'][-1]
    outcomes=[]
    for i,(cmd,t)in enumerate(zip(cmds,trace,strict=True)):
        assert hx(views[i])==t['before']and hx(views[i+1])==t['after']
        x=b.observation(row['goal'],cmds[:i],views[:i+1])
        suggestion=x['suggestion'];hit=bool(suggestion and cmd.lower()==w.click(suggestion))
        assert t['suggested']==bool(suggestion)and hit==t['agrees']
        outcomes.append([int(bool(suggestion)),int(hit)])
    return outcomes
def stats(rows,original):
    counts=collections.Counter()
    assert rows
    for row,old in zip(rows,original,strict=True):
        facts=validate(row,old)
        counts['games']+=1
        counts['actions']+=len(facts)
        counts['eligible']+=sum(row['legal'])
        counts['offers']+=sum(x[0]for x in facts)
        counts['matches']+=sum(x[1]for x in facts)
    return dict(counts)
def read_folder(node,m,arm,view):
    path=OUT/node;d=load(path/'checked.json')
    assert d['job']==node and d['sources']==pins() and d['model']==m
    name=arm+'_'+view
    data=path/(name+'.jsonl.gz')
    assert sha(data)==d['files'][name]
    with gzip.open(data,'rt')as f:rows=[json.loads(x)for x in f]
    assert stats(rows,source(m,arm,view))==d['stats'][name]
    return rows
def common(x,y):
    ids={v['id']for v in x}&{v['id']for v in y}
    pair=[[v for v in rows if v['id']in ids]for rows in (x,y)]
    assert [z['id']for z in pair[0]]==[z['id']for z in pair[1]]
    return pair
def produce(model):
    path=OUT/os.environ['SLURM_JOB_ID'];path.mkdir(parents=True)
    files={};totals={};panels={}
    with w.shop()as env:
        for view in ('cue','none'):
            both=[]
            for arm in ('I','A'):
                name=arm+'_'+view
                src=source(model,arm,view);rows=[]
                dest=path/(name+'.jsonl.gz')
                with gzip.open(dest,'xt',compresslevel=3)as f:
                    for j in range(0,len(src),48):
                        subset=src[j:j+48]
                        for d,orig in zip(b.o.restore(env,subset),subset,strict=True):
                            d['legal']=[v['legal']for v in orig['trace']]
                            print(json.dumps(d,separators=(',',':')),file=f);rows.append(d)
                totals[name]=stats(rows,src);both.append(rows)
                files[name]=sha(dest);print(name,totals[name],flush=True)
            a,c=common(*both)
            panels[view]=dict(shared=len(a),identical=sum(x['cmds']==y['cmds']for x,y in zip(a,c,strict=True)))
            print(view,panels[view],flush=True)
    n=sum(v['games']for v in totals.values())
    assert env.summary==dict(n=n,settled=n,actions=sum(v['actions']for v in totals.values()))
    freeze(path/'checked.json',dict(job=path.name,model=model,sources=pins(),stats=totals,files=files,panels=panels))
if __name__=='__main__':
    os.umask(0o077);produce(sys.argv[1])
