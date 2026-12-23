"""Reweight the existing successes by coverage, unique positions and trajectory lengths."""
import os,sys,sqlite3,random,contextlib
from pathlib import Path
from bxproof import ROOT,load,sha
import same1198 as w
from same1198 import a,b,g,l,VIEWS
import continue1203 as c
from trace499 import hx
OUT=ROOT/'results/program/1204'
PLAN=ROOT/'notes/1204_pre.md'
BASE=w.pins
ARGS=w.verify_args
MODES=('unique','all','full','complete')
def pins(env,m,donor):
    files=(PLAN,Path(__file__),Path(c.__file__),Path(c.h.__file__),ROOT/'src/trace499.py')
    return {**BASE(env,m,donor),**{str(p.relative_to(ROOT)):sha(p)for p in files}}
def check_args(args):
    env,m,seed,donor,arm,view,schedule,mode=args
    assert schedule in MODES and mode in VIEWS
    size='all'if schedule in ('all','complete')else'common'
    ARGS([env,m,seed,donor,arm,view,size,mode])
    return env,m,int(seed),donor,arm,view,schedule,mode
def positions(pool,n):
    assert 0<n<=len(pool)
    if n==1:return [pool[0]]
    picked=[pool[(2*j*(len(pool)-1)+n-1)//(2*(n-1))]for j in range(n)]
    assert len(set(picked))==len(picked)==n and picked[0]==pool[0]and picked[-1]==pool[-1]
    return picked
def eligible(env,z):
    return list(a.ar.eligible(z))if env=='alf'else [j for j,ok in enumerate(z['legal'])if ok]
def pick(env,donor,arm,view,schedule):
    size='all'if schedule in ('all','complete')else'common'
    data,rec=g.pair(env,donor,arm,size)
    assert rec==load(g.INDEX)['panels']['/'.join((env,donor,arm,size))]['record']
    name='key'if env=='alf'else'id'
    idx={};ids=[]
    for k,z in enumerate(data[view]):
        key=z[name];ids.append(key)
        keep=eligible(env,z);assert keep
        if schedule=='unique':
            alt=data[VIEWS[view=='none']][k]
            assert key==alt[name]
            n=min(len(keep),len(eligible(env,alt)),8 if env=='alf'else 10)
            use=positions(keep,n)
        elif schedule=='all'and env=='alf':
            use=[keep[(2*j+1)*len(keep)//16]for j in range(8)]
        else:use=keep
        idx[key]=use
    assert len(ids)==len(idx)and hx(ids)==rec['tasks'][view]
    vals=sum(map(len,idx.values()))
    repeated=vals-sum(len(set(q))for q in idx.values())
    if schedule!='all':assert not repeated
    audit=dict(lessons=vals,games=len(ids),repeated=repeated,selected=hx(idx),sizes=hx([(k,len(idx[k]))for k in ids]),
               min_size=min(map(len,idx.values())),max_size=max(map(len,idx.values())),keys=hx(ids))
    return rec['jobs'][view],data[view],idx,audit
def household(tk,rows,idx,seed,mode):
    inputs=[];targets=[]
    for z in rows:
        ss=z['steps'];key=z['key']
        for pos,i in enumerate(idx[key]):
            step=ss[i];cmd=step['cmd']
            assert cmd in step['menu']
            hist=[(v['cmd'],t['obs'])for v,t in zip(ss[:i],ss[1:i+1])]
            inputs.append((ss[0]['obs'],hist,step['menu']))
            targets.append((key+'_'+str(pos),cmd,i))
    msgs,meta=a.s.prompts(tk,inputs,mode)
    order=list(range(len(inputs)));random.Random(seed).shuffle(order)
    batches=[[(targets[i][0],msgs[i],targets[i][1],1.)for i in order[j:j+8]]for j in range(0,len(order),8)]
    xs=l.tokenize(tk,batches)
    return xs,dict(games=len(rows),inputs=hx(xs),labels=hx([targets[i]for i in order]),
            stats=l.summarize(xs),order=hx([targets[i][0]for i in order]),
            shown=len(order)*int(mode=='cue'),render_info=hx(meta))
def fit_data(tk,args):
    env,m,seed,donor,arm,view,schedule,mode=check_args(args)
    job,rows,idx,audit=pick(env,donor,arm,view,schedule)
    if env=='alf':
        xs,ds=household(tk,rows,idx,seed,mode)
    else:
        orig=b.schedule
        def choose(row,subset):
            assert subset=='all'
            return idx[row['id']]
        b.schedule=choose
        try:
            with c.provide(env,job,donor,arm,view,'all',rows):
                xs,ds=b.dataset(tk,job,donor,arm,view,'all',mode,seed)
        finally:b.schedule=orig
        assert ds['repeats']==audit['repeated']
    assert ds['stats']['n']==audit['lessons'] and ds['games']==audit['games']
    assert len(xs)==(audit['lessons']+7)//8
    return xs,dict(ds,collector=job,audit=audit)
def test(env,m):
    for n in range(1,51):
        for z in range(1,n+1):assert len(positions(list(range(n)),z))==z
    w.configure(env,m);tk=l.c.get_tokenizer(m)
    donor='o37';arm='A';seed={'alf':116801,'shop':119101}[env]
    paired={}
    for schedule in MODES:
        for v in VIEWS:
            held=None
            for mode in VIEWS:
                args=[env,m,str(seed),donor,arm,v,schedule,mode]
                xs,ds=fit_data(tk,args)
                audit=ds['audit']
                match=[ds['order'],ds['labels'],audit,ds['stats']['out'],ds.get('clipped')]
                if held is None:held=match
                assert held==match
                if schedule=='unique':
                    idx=[audit[k]for k in ('games','lessons','sizes','keys')]+[ds['order']]
                    assert paired.setdefault(schedule,idx)==idx
                if schedule=='all':
                    source,rows,_,_=pick(env,donor,arm,v,schedule)
                    control,rec=c.dataset(tk,env,source,donor,arm,rows,v,'all',mode,seed)
                    assert control==xs and ds['labels']==rec['labels']
                print(env,m,schedule,v,mode,audit['games'],audit['lessons'],audit['repeated'],ds.get('clipped'),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(*sys.argv[2:])
    else:
        assert sys.argv[1]in ('run','check')
        w.OUT=OUT;w.pins=pins;w.verify_args=check_args;w.fit_data=fit_data
        if sys.argv[1]=='run':w.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
        else:w.run(sys.argv[3:],sys.argv[2],True)
