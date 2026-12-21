"""389. Private evaluation after online reconstruction finished. No evaluation record feeds training."""
from paidaudit import ROOT,OUT,args,name,manifest,verified,stage,dest,seal
from paid import NS,public,init,sha,write,read,block,start,apply,take,assemble,reduce_panel,serve
from streamjudge import oracle,lookup
from schoolscore import execute,partition
from classpanel import as_labels
from querystats import csvfile
import sys,csv,numpy as np,collections,math
def full(v,f,obs,inc):
    rows={}
    for u in f:
        t=v[u]
        y=np.array([int(z is not None and t is not None and z[t[0]]==t[1])for z in f[u]])
        s=inc[u]['inc'];row=obs[u]
        g=reduce_panel(row['eq'],s if s>=0 else None)
        x=as_labels(g,y)
        assert s==g.inc
        rows[u]=NS(y=y,g=g,x=x,v=int(x.sum()),c=int(y.sum()),U=int(y.max()),S=int(y[s])if s>=0 else 0,
            vote=int(y[inc[u]['vote']])if s>=0 else 0,tokens=sum(a['inp']for a in row['docs']),
            out=sum(a['out']for a in row['docs']),cap=sum(int(not a['eos'])for a in row['docs']))
    return rows
def get(v,ids,body,truth,env=None):
    docs={u:body[u]['docs']for u in ids}if env is None else body
    obs,f,c=assemble(v,ids,docs,execute,partition)
    return obs,f,c
def row(x):
    d,g,m=map(int,x.y)
    return dict(D=d,G=g,M=m,single=x.c/3,coverage=x.U,projected=x.v,lost=x.U-x.v,miss=x.U-x.S,chosen=x.S,
        vote=x.vote,overvote=x.S-x.vote,total=x.c,duplicate=x.c-x.U,valid=x.g.raw_valid,classes=x.g.m,
        unique=int(x.c==1),both=d*g,all=int(x.c==3),memory_only=m*(1-d)*(1-g),direct_only=d*(1-m)*(1-g),
        external_only=x.U-d,weights_only=x.U-m,retrieval_gain=m-d,input=x.tokens,output=x.out,exhausted=x.cap)
def onstream(a,v,t,f,r,truth):
    U=block(v,a,t)
    pub=read(f/'public.json');assert U==pub['ids']
    b=pub['panel'];ch=pub['policy']
    obs,fp,c=get(v,U,b,truth);assert obs==b and c==pub['calls']
    allrows=full(truth,fp,obs,ch)
    rec=read(f/'history.json');active=a.arm in ('separate','nested','blend')
    # Validation only. For the unredirected counterfactual use the alternative grade at a skipped action.
    send,close=oracle(a.size)(U,fp,obs)
    direct=take(a,t,U,obs,ch,send,redirect=False);close()
    assert (direct.W,direct.M,[x['uid']for x in direct.H])==(rec['W'],rec['M'],rec['harness'])
    assert [x['uid']for x in rec['events']if x['review']]==rec['harness']
    W={u for u,q in rec['W']};M={u for u,q in rec['M']}
    rows=[]
    for k,(actual,other)in enumerate(zip(rec['events'],direct.log)):
        u=actual['uid'];z=allrows[u];y=z.y;g=z.g
        assert actual['uid']==other['uid']and (g.m==0)==(actual['send']<0)
        assert actual['virtual']==other['virtual']==other['send']and actual['live']==other['live']
        assert actual['review']==other['review']
        served=int(actual['grade']or 0);unfiltered=int(other['grade']or 0)
        if g.m:
            assert served==y[actual['send']]and unfiltered==y[actual['virtual']]
        if actual['skip']:
            assert active and not actual['review']and g.m>1
            assert actual['send']==g.inc!=other['send']
            assert not actual['live'][g.slot[other['send']]]
            assert u not in W and u not in M
        else:assert actual==other
        expected=base=0.;p_cut=0.
        if g.m:
            p=serve(g,0 if a.arm in ('greedy','all')else a.alpha)
            base=expected=float(p@z.x)
            assert g.rep[0]==g.inc
            if active:
                at=[j for j in range(1,g.m)if not actual['live'][j]]
                rj=p.copy()
                for j in at:rj[0]+=rj[j];rj[j]=0.
                expected=float(rj@z.x);p_cut=sum(p[j]for j in at)
                assert np.isclose(expected-base,a.alpha*sum(z.S-z.x[j]for j in at))
        extra=dict(issued=int(g.m>0),served=served,raw=unfiltered,expected=expected,raw_expected=base,
            improvement=served-unfiltered,expected_gain=expected-base,redirect=int(actual['skip']),could_redirect=p_cut,
            virtual_disagree=int(actual['virtual']!=g.inc),disagree=int(actual['send']!=g.inc),H=int(actual['review']),
            W=int(u in W),Mstore=int(u in M),shared=int(u in W and u in M),W_missed=int(u in W and not z.S),
            W_solo=int(u in W and z.c==1),memory_direct=int(u in M and y[0]),W_nondirect=int(u in W and not y[0]))
        assert u not in W|M or served==1
        rows.append(dict(uid=u,db=v['work'][u]['db'],step=t,position=k,**row(z),**extra))
    return rows
def phase(a,v,env,t,f,truth):
    ids=v['dev']
    if t:
        q=read(f/'deployment.json')
        assert q['ids']==ids
        obs,fp,c=get(v,ids,q['panel'],truth)
        assert obs==q['panel']and c==q['calls']
        choice=q['policy']
    else:
        obs,fp,c=get(v,ids,start(a.size,v,ids),truth,env)
        choice=apply(env,ids,obs,None)
    z=full(truth,fp,obs,choice)
    return [dict(uid=u,db=v['work'][u]['db'],step=t,**row(z[u]))for u in ids]
def summarize(rows,omit):
    return dict(n=len(rows),dbs=len(set(q['db']for q in rows)),
        **{key:sum(q[key]for q in rows)for key in rows[0]if key not in omit})
def run(s,arm,seed):
    a=args(s,arm,seed);d,z,audit=verified(a)
    folder=dest(a)
    assert not (folder/'scores.json').exists()
    v=public();env=init(v)
    truth,_=lookup(s,4)
    before=phase(a,v,env,0,None,truth)
    dev=[*before];train=[]
    omit={'uid','db','step','position'}
    perf=[dict(step=0,**summarize(before,omit))];hist=[]
    for t in range(1,a.blocks+1):
        f,r=stage(d,t,z)
        stream=onstream(a,v,t,f,r,truth)
        cases=phase(a,v,env,t,f,truth)
        tr=summarize(stream,omit);ev=summarize(cases,omit)
        assert tr['served']==audit['stages'][t-1]['committed']and tr['redirect']==audit['stages'][t-1]['redirections']
        train.extend(stream);dev.extend(cases)
        perf.append(dict(step=t,**ev));hist.append(dict(step=t,**tr))
        print('stream',s,arm,t,*[round(tr[h],3)for h in ('served','W','Mstore','shared','H','redirect','improvement','expected_gain')],flush=True)
        print('deployment',s,arm,t,*[round(ev[h]*100/ev['n'],3)for h in ('D','G','M','single','coverage','vote','chosen')],flush=True)
    assert len(dev)==1244*(a.blocks+1)and len(train)==len(set(q['uid']for q in train))==4311
    for tag,x in [('stream',train),('cases',dev),('stages',perf),('service',hist)]:csvfile(folder/(tag+'.csv'),x)
    print('frozen',s,arm,seed,write(folder/'scores.json',dict(source=sha(seal(a)),
        code=sha(ROOT/'src'/'paideval.py'),files={p.name:sha(p)for p in folder.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])
