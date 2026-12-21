"""410. Replay a fixed agent trajectory and intervene only on its post-block deployments."""
from pathlib import Path
import os
os.environ['OPENBLAS_CORETYPE']='Prescott'
from lessons410 import ROOT,OUT,sha,read,write,teach,approval,perform,sys,time
from streamaudit import args,verified,stage,public,seal
from streams import block
def folder(s,k):return OUT/f'follow410_{s}_{k}'
def setup(s,k):
    a=args(s,'all',k);source,z,replayed=verified(a)
    inputs=[ROOT/'src'/(p+'.py')for p in ['follow410','lessons410','quality398','lessons398','edits396','mine395','treeops',
          'schoolscore','streamaudit','streams','sql_guard']]+[ROOT/'notes'/'410_refresh_pre.md',seal(a)]
    return a,source,z,{p.name:sha(p)for p in inputs}
def run(s,k):
    a,source,z,proof=setup(s,k)
    d=folder(s,k);d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    w=public();book={};old=None;hist=[]
    for t in (1,2,3):
        start=time.monotonic()
        x=d/str(t);x.mkdir(exist_ok=True)
        f,r=stage(source,t,z)
        train=read(f/'public.json');log=read(f/'history.json')
        assert train['ids']==block(w,a,t)and log['W']==log['M']
        for event in log['events']:
            u=event['uid']
            if event['grade']:
                assert u not in book and event['send']==train['policy'][u]['inc']
                book[u]=approval(u,train['panel'][u],event['send'])
        assert all(book[u]['approved'][0]==q for u,q in log['W'])
        model=teach(w,book)
        cost=time.monotonic()-start
        print('library',s,k,t,round(cost,2),model['counts'],flush=True)
        dev=read(f/'deployment.json')
        assert dev['ids']==w['dev']
        out,obs,F=perform(w,w['dev'],dev['panel'],dev['policy'],model,old)
        if t==1:old=model
        hist.append(dict(model=write(x/'learned.json',model),policy=write(x/'public.json',out),
                         executions=write(x/'signatures.json',F),training=cost,total=time.monotonic()-start))
        print('offered',s,k,t,round(hist[-1]['total'],2),
            {c:sum(u['send']>=3 for u in decisions)for c,decisions in out['actions'].items()},flush=True)
    print('frozen',s,k,write(d/'complete.json',dict(inputs=proof,steps=hist)))
if __name__=='__main__':run(*sys.argv[1:])

