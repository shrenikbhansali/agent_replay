"""312 | Fixed feedback history, train and query scores before/after, independently switch the two refits."""
from teach_numpy import select
if __name__=='__main__':select()
import csv,sys,itertools,time,math
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from teach_grade import (ROOT,OUT,read,sha,State,boards,pack,unpack,AREACODES,rulebook,squash,references,correct,predict,
   save,sequence,approved,Meta,terms,verify_asset,completed,verify,scores)
import port_live,teach_state
from swap_summary import clusters
from graph_engine import planner
from fresh_fit import transform,hashed
from successor import fit_pair
from joint_agent import MODES
from api_report import save
def records(file):
    with file.open()as f:return list(csv.DictReader(f))
def get_name(m,a,pol):
    if pol=='P':return f'live299_{m}_{a}_portable_normal_full_299_a'
    if pol=='U':return f'live305_{m}_{a}_uniform_portable_normal_full_299_a'
    if pol=='L':return f'live299_{m}_{a}_uniform_normal_full_299_a'
    raise KeyError(pol)
def history(name):
    learner=port_live if 'live299_'in name else teach_state
    d=completed(name)
    q=SimpleNamespace(**read(d/'args.json'));ledger=read(d/'done.json')
    assert name==learner.label(q)==ledger['name']
    h=verify(d,['lmcore.py']+[p.name for p in learner.ingredients()if p.suffix=='.py'])
    assert all(sha(p)==h[p.name]for p in learner.ingredients())
    report,=records(OUT/f'eval_{name}_report.csv')
    assert d.name.endswith('_'+report['job'])
    rec=[verify_asset(d,sig,f'stage{i}.json')for i,sig in enumerate(ledger['stages'])]
    obs=[approved(verify_asset(d,L['feedback'],f'feedback{i}.json'))for i,L in enumerate(rec)]
    archive={u:z for m in obs for u,z in m.items()}
    last=rec[-1]
    assert len(archive)==int(report['pool'])==last['archive'] and q.acquire=='full'
    post=[]
    for idx,L in enumerate(rec):
        tab=sequence(d,L,idx)
        n=len(verify_asset(d,L['pre']['lookup'],f'pre{idx}.json'))
        v={}
        for reason,keys,x in tab[n:]:
            assert not set(v).intersection(keys)
            v.update(zip(keys,x))
        assert len(v)==L['post']['n']
        post.append(v)
    ref={r['uid']:int(r['joint'])for r in records(OUT/f'eval_{name}_cases.csv')if r['agent']=='full'}
    return SimpleNamespace(name=name,d=d,ledger=ledger,rec=rec,archive=archive,post=post,ref=ref,args=q,groups=obs)
def query_state(state,cal,qdev,allcases,book,dev):
    u,width=state.emit(allcases,book,dev)
    t={k:squash(qdev[k],cal,1.)*width[k]for k in dev}
    program={k:book[k].emit(state.plan.program)for k in dev}
    mem={k:u[k]-program[k]for k in dev}
    return t,program,mem
def fit(fitmeta,raw,terms,alpha,reuse=None):
    results={};cal=[];other={}
    for k in MODES:
        kernel=fitmeta.channels[k];f=kernel.f
        v=np.asarray([raw[c]for c in kernel.coords])
        if reuse is None:
            c=v[hashed(kernel.coords,96)];center=(float(c.mean()),max(float(c.std()),.01))
        else:center=reuse[len(cal)]
        cal.append(center)
        t=transform(v,center)
        try:s=fit_pair(f,kernel.A,t,terms,alpha,limit=1500)
        except AssertionError:s=fit_pair(f,kernel.A,t,terms,alpha,limit=5000,tol=1.e-14)
        results[k]=s;other[k]=dict(z=v,t=t)
    return fitmeta.issue(results),cal,results,other
def swaps(b,parts,ref):
    out={}
    for ix in itertools.product(range(2),repeat=3):
        z=sum(parts[j][i]for i,j in enumerate(ix))
        out['s'+''.join(map(str,ix))]=correct(predict(b,z),ref)
    for j,p in enumerate(parts):
        t,w,m=p
        for k,v in dict(model=t,cheap=w+m,rules=w,portable=t+w).items():
            out[k+str(j)]=correct(predict(b,v),ref)
    a=out['s000'];b=out['s100'];c=out['s111']
    out.update(direct=b-a,rewrite=c-b,total=c-a,new=int(b>a),erased=int(b>a and c==a),recover=int(b<a and c==a),
               newhelp=int(c>b),newharm=int(c<b),aid=out['cheap1']-out['cheap0'],model=out['model1']-out['model0'])
    return out
def margins(b,parts,ref,mode):
    js=[i for i,j in ref['nodes']]
    items=ref['nodes']if mode=='node'else ref['links']
    ix=planner(b,mode,js).exchanges(items)
    if not ix:return []
    vals=np.array([[[v[i]-v[j]for v in triple]for triple in parts]for i,j in ix],float)
    assert np.isfinite(vals).all()
    t,w,m=(vals[:,1]-vals[:,0]).T
    base=vals[:,0].sum(axis=1);fixed=base+t;after=vals[:,1].sum(axis=1)
    rows=[]
    for h in range(len(ix)):
        u=float(t[h]);v=float(w[h]);r=float(m[h])
        rows.append(dict(mode=mode,i=ix[h][0],j=ix[h][1],neural=u,rule=v,record=r,all=u+v+r,
            before=base[h],fixed=fixed[h],after=after[h]))
    return rows
def stats(rows):
    if not rows:return {}
    t,w,m,b,x,z=[np.array([r[k]for r in rows])for k in ['neural','rule','record','before','fixed','after']]
    s=w+m
    return dict(n=len(rows),up=np.mean(t>.01),down=np.mean(t<-.01),
                rev=np.mean((t>.01)&(s+t<-.01)),back=np.mean((t<-.01)&(s+t>.01)),
                worsen=np.mean((t>.01)&(x>.01)&(z<-.01)),breaks=np.mean((t>.01)&(b>.01)&(z<-.01)),
                improve=np.mean((t<-.01)&(x<-.01)&(z>.01)),rescued=np.mean((t<-.01)&(b<-.01)&(z>.01)),
                disp=-float(t@s)/max(1.e-10,float(t@t)),program=-float(t@w)/max(1.e-10,float(t@t)),
                memory=-float(t@m)/max(1.e-10,float(t@t)),neural=t.mean(),external=s.mean(),total=(t+s).mean())
def run(m,a,pol):
    start=time.monotonic();name=get_name(m,a,pol)
    h=history(name);p=terms(h.args)
    area=AREACODES[a]
    dev=boards(area,'dev');stream=boards(area,'stream')
    bs={**stream,**dev}
    book={u:rulebook(bs[u],area)for u in [*h.archive,*dev]}
    meta=Meta(stream,book,h.archive)
    prior=scores('olmo'+m,area)
    z0={c:prior['stream',c[0]][c[1]]for k in meta.channels.values()for c in k.coords}
    q0={u:prior['dev',u]for u in dev}
    q1=unpack(dev,dev,verify_asset(h.d,h.ledger['dev'],'dev.npy',np.load))
    last=h.rec[-1]
    alpha,view=(teach_state.exposure(h.args,True)if name.startswith('live305_')else port_live.exposure(h.args,True))
    assert view=='portable' and alpha==float(pol[0]in 'PU')
    new=State.load(h.d,3,last['public'])
    ext1=query_state(new,last['cal'],q1,bs,book,dev)
    w1=verify_asset(h.d,h.ledger['deployed'],'deployment.npy',np.load)
    assert np.allclose(pack(dev,dev,{k:sum(v[k]for v in ext1)for k in dev}),w1,rtol=1.e-10,atol=1.e-10)
    for i,k in enumerate(MODES):
        C=meta.channels[k].coords
        vals=[h.post[-1][C[x]]for x in hashed(C,96)]
        assert np.allclose(last['cal'][i],[np.mean(vals),max(.01,np.std(vals))],atol=1.e-10)
        assert all(x in h.post[-1]for x in C)
    print('checked',name,len(z0),len(h.post[-1]),round(time.monotonic()-start,2),flush=True)
    # Reproduce the originally issued strategy from just its raw measurements, excluding answers.
    check,s,_,_=fit(meta,h.post[-1],p,alpha)
    from teach_grade import delta
    assert np.allclose(last['cal'],s,rtol=1.e-10)
    err=delta(new,check,book,h.archive)
    rec=query_state(check,s,q1,bs,book,dev)
    top=max(float(np.max(abs(sum(v[u]for v in rec)-sum(v[u]for v in ext1))[np.isfinite(q1[u])]))for u in dev)
    flipped=sum(predict(dev[u],sum(v[u]for v in rec))!=predict(dev[u],sum(v[u]for v in ext1))for u in dev)
    print('refit check',m,a,pol,alpha,err,top,flipped,flush=True)
    assert top<.006 and flipped==0
    old,c0,_,_=fit(meta,z0,p,alpha)
    ext0=query_state(old,c0,q0,bs,book,dev)
    fixed,_,_,_=fit(meta,h.post[-1],p,alpha,c0)
    alt=query_state(fixed,c0,q1,bs,book,dev)
    # From here on all three scores and their components exist for each request. Labels for reporting only.
    ref=references(area,'dev',dev)
    out=[];full=[];pairs=[];tot=[]
    for kind,v in [('main',ext1),('fixed',alt)]:
        tab=[];pool=[]
        for u,b in dev.items():
            parts=[tuple(j[u]for j in group)for group in (ext0,v)]
            z=swaps(b,parts,ref[u])
            if kind=='main':assert z['s111']==h.ref[u]
            row=dict(uid=u,group=ref[u]['group'],calibration=kind,raw0=correct(predict(b,q0[u]),ref[u]),raw1=correct(predict(b,q1[u]),ref[u]),**z)
            for mode in MODES:
                rows=margins(b,parts,ref[u],mode)
                for r in rows:r.update(uid=u,group=ref[u]['group'],calibration=kind)
                pool.extend(rows)
            tab.append(row)
        for mode in [*MODES,'combined']:
            sub=[r for r in pool if r['mode']==mode or mode=='combined']
            desc=stats(sub)
            tot.append(dict(calibration=kind,mode=mode,**desc))
        pairs.extend(pool)
        full.extend(tab)
        keys=[k for k in tab[0]if k not in ('uid','group','calibration')]
        vals=np.array([[v[k]for k in keys]for v in tab],float)
        grouped=clusters([v['group']for v in tab],vals,312)
        for k,r in zip(keys,grouped):out.append(dict(name=name,calibration=kind,measure=k,**r))
        print('result',m,a,pol,kind,*[round(float(vals[:,keys.index(k)].mean()*100),2)for k in ('raw0','raw1','s000','s100','s111','new','erased')],
           *[round(tot[-1][j],4)for j in ('up','rev','disp','program','memory')],round(time.monotonic()-start,2),flush=True)
    tag=f'checked312_{m}_{a}_{pol}'
    for suffix,rows in [('summary',out),('cases',full),('pairs',pairs),('components',tot)]:
        save(OUT/(tag+'_'+suffix+'.csv'),rows)
    print('validated',tag,len(full),len(pairs),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    m,a=sys.argv[1:3]
    old=get_name
    from response_seeds import index
    get_name=lambda m,a,p:old(m,a,p) if len(p)==1 else index(m,a,p)
    for s in sys.argv[3:]:
        for pol in ('PUL' if s=='299' else 'PULV'):run(m,a,pol+('' if s=='299'else s))
