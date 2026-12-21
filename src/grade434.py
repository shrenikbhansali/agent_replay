"""Actual effect of each registered rollout, after freezing every decision."""
from choose434 import ROOT,DIR,ELECTIONS,CELLS,RANKS,PRIMARY,np,group,prepare,file,proof,name,key,compute,storepath,csvfile,sha,read,write
from grade432 import references,lookup,checks,dump
from split432 import SIZES,SEEDS,WAYS
from collections import defaultdict
import os,time
FINAL=DIR/'scores'
def lock():
    p=DIR/'elected.json'
    z=read(p)
    assert z['files']==proof()and z['csv']==sha(DIR/'decisions.csv')
    assert z['hashes']=={name(*c):sha(storepath(*c))for c in CELLS}
    return sha(p)
def evaluate(g,z,dec,Y):
    I=g.r['ids'];n=g.n;b=g.b
    R=np.array([Y[u]for u in I],int);A=R[:,0];change=R[:,1]-A
    index={u:j for j,u in enumerate(I)}
    test=lambda x:np.array([x[index[u]]if u in index else sum(Y[u])for u in b.T],int)
    base=test(A)
    pilot=sum(y for u,j,y in g.L)
    singles=sum(sum(Y[u])for u in b.U if len(Y[u])==1)
    totalA=singles+int(A[:n].sum())
    pendingA=int(A[:n][g.T].sum());pilotA=totalA-pendingA
    deployment={'plurality':base}
    for arm in RANKS:
        D=np.array(g.r['deploy'][arm],int)
        deployment['fixed_'+arm]=test(A+D*change)
    out=[];partials=[]
    for tag,record in dec.items():
        arm,mode=tag.split('__');q=record['summary']
        v=z['panels'][arm];score,order,types,J,votes=prepare(g,v,mode.startswith('group'))
        m=np.zeros(len(I),int);m[record['switch']]=1
        actual=change[J]*g.T[J]
        assert np.isin(actual,[-1,0,1]).all()and (abs(votes)+abs(actual)<=1).all()
        assert q['raw']==int(m[J]@votes)
        real=int(m[J]@actual)
        assert real==int((m[:n]*change[:n])[g.T].sum())
        assert q['delayed']==int(m[:n][g.T].sum())and q['n']==int(m[J].sum())
        opt=0;maxerr=0;maxerrraw=0
        for p in record['panels']:
            group_id=p['group']
            where=np.flatnonzero(types[J]==group_id)
            assert len(where)==p['n']
            scores=np.r_[0,votes[where].cumsum()]
            gains=np.r_[0,actual[where].cumsum()]
            best=int(max(gains));opt+=best
            assert p['score']==scores[p['k']]
            u=J[where]
            assert np.array_equal(m[u],np.arange(len(u))<p['k'])
            if p['k']>0:
                assert record['cuts'][str(group_id)]==int(u[p['k']-1])
            # Include the empty prefix. Test coverage of every allowed prefix simultaneously.
            if p['L']<0:
                from choose434 import bonf
                charges=bonf(len(where))
            elif p['L']==0:charges=np.zeros(len(gains),int)
            else:charges=np.arange(len(gains))//p['L']
            maxerr+=int(max(scores-gains-charges))
            maxerrraw+=int(max(scores-gains))
            partials.append(dict(size=g.s,seed=g.k,way=g.w,policy=tag,**p,actual=int(gains[p['k']]),
                optimal=best,optimal_k=int(np.argmax(gains)),gain_zero=int(gains[p['positive']]),
                max_error=int(max(scores-gains)),min_error=int(min(scores-gains))))
        accept=q['affirm'];score_all=test(A+m*change);score_gate=test(A+accept*m*change)
        deployment[tag+'_raw']=score_all;deployment[tag+'_screen']=score_gate
        ag=int(accept*real);fixed=np.array(g.r['deploy'][arm],int)
        natural=int(fixed[J]@actual);assert opt>=max(real,0,natural)
        assert real<=q['delayed'] and abs(real)<=q['n']
        tr=int(sum(g.T))
        d=dict(size=g.s,seed=g.k,way=g.w,policy=tag,**q,
            examples=len(b.A),tasks=len(b.U),pending=tr,base=pendingA,
            pilot=pilot,pilot_base=pilotA,explore=pilot-pilotA,
            gain=real,adopted=ag,improved=int((actual[m[J]>0]>0).sum()),
            lost=int((actual[m[J]>0]<0).sum()),optimum=opt,fixed=natural,
            gap=real-opt,policy_regret=opt-ag,
            covered=int(real>=q['lower']),allcovered=int(maxerr<q['cut']),
            falseapprove=int(accept and real<=0),multiple_error=int(maxerr),
            whole=pilot+pendingA+ag,alwaysA=totalA,whole_gain=pilot-pilotA+ag,
            devN=len(b.T),devA=int(base.sum()),dev=int(score_gate.sum()),
            devraw=int(score_all.sum()),devgain=int((score_gate-base).sum()))
        assert d['covered']>=d['allcovered']and (not d['falseapprove']or not d['covered'])
        out.append(d)
    return out,partials,deployment
def run():
    os.umask(0o077);keylock=lock()
    FINAL.mkdir(exist_ok=True)
    for c in CELLS:
        g=group(*c)
        assert read(storepath(*c))==compute(g)
        print('vote check',*c,flush=True)
    assert keylock==lock()
    t,x=lookup('7',6)
    rows=[];parts=[];cases=defaultdict(list);db=None
    for s,k,w in CELLS:
        g=group(s,k,w);Y=references(g,t,x)
        a,b,F=evaluate(g,read(file(s,k,w)),read(storepath(s,k,w)),Y)
        rows+=a;parts+=b
        if db is None:db=np.array([g.b.W[u]['db']for u in g.b.T])
        assert db.tolist()==[g.b.W[u]['db']for u in g.b.T]and len(set(db))==28
        assert set(db).isdisjoint({g.b.W[u]['db']for u in g.b.U})
        for f,v in F.items():cases[s,w,f].append(v)
        np.savez_compressed(FINAL/(name(s,k,w)+'.npz'),ids=g.b.T,**F)
        d=next(r for r in a if r['policy']==key(PRIMARY,'line'))
        print('assess',s,k,w,[d[f]for f in ('n','lower','gain','adopted','raw','fixed','optimum','devgain')],flush=True)
    for s in SIZES:
        C={w+'_'+f:np.stack(v).mean(0)for (m,w,f),v in cases.items()if m==s}
        for w in WAYS:
            assert np.array_equal(C[w+'_plurality'],C['all_plurality'])
            for f,q in list(C.items()):
                if f.startswith(w+'_'):C[f+'-A']=q-C[w+'_plurality']
            for mode in ('line','flat','group_line','group_flat','bonf'):
                for arm in ('raw','screen'):
                    tag=w+'_'+key(PRIMARY,mode)+'_'+arm
                    C[tag+'-fixed']=C[tag]-C[w+'_fixed_'+PRIMARY]
        C['release_effect']=C['all_'+key(PRIMARY,'line')+'_screen']-C['half_'+key(PRIMARY,'line')+'_screen']
        dump(FINAL,'dev_'+s,db,np.ones(len(db),bool),C)
    csvfile(FINAL/'rollout.csv',rows);csvfile(FINAL/'groups.csv',parts)
    print('done',len(rows),write(FINAL/'verified.json',dict(order=keylock,private=checks('7',6),
        grade=sha(ROOT/'src'/'grade434.py'),outputs={p.name:sha(p)for p in sorted(FINAL.iterdir())if p.suffix in ('.csv','.npz')})),flush=True)
if __name__=='__main__':run()

