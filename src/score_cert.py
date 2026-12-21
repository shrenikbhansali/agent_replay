"""292. First-decision query accounting and exact equality against a bounded, lazy-dense agent."""
from types import SimpleNamespace
import numpy as np,sys,argparse,time
from live_grade import replay,AREACODES,references,OUT,save,checks
from live_data import required
from graph_engine import planner,route_path
from plan_cert import paths,equal,names
from teaching import select,violations
MARGIN=.5
EPS=1.e-8
def moments(bs,plans,z):
    x=[[],[]]
    for u,plan in plans.items():
        for i,j in required(bs[u],plan):x[int(i!=j)].append(float(z[u][i,j]))
    r=tuple((float(np.mean(v)),max(.01,float(np.std(v))))for v in x)
    assert np.isfinite(r).all()
    return r
def squash(z,cal,B,kind='std'):
    d=np.eye(len(z),dtype=bool)
    a,c=cal
    mu=np.where(d,a[0],c[0]);sd=np.where(d,a[1],c[1])
    if kind=='bound':sd=B
    if kind=='raw':mu=0.;sd=B
    t=B*np.clip(np.tanh((z-mu)/sd),-1.+1.e-11,1.-1.e-11)
    assert (np.abs(t[np.isfinite(t)])<B).all()
    return t
def evaluate_menu(menu,cheap,residual,bound,margin=MARGIN,audit=True):
    d=menu.first(cheap)
    if d is None:return None,(0,0,0,0)
    one=select(menu,cheap,bound,0.,cushion=EPS)
    two=select(menu,cheap,bound,margin,cushion=EPS)
    assert set(one)<=set(two)
    a={e:cheap[e]+(residual[e]if e in one else 0.)for e in menu.entries}
    t=menu.first(a)
    if audit:
        assert t==menu.first(cheap+residual)
        g={e:cheap[e]+(residual[e]if e in two else 0.)for e in menu.entries}
        assert t==menu.first(g)
        h=violations(menu,t,cheap+residual,margin)
        assert h==violations(menu,t,g,margin)
        assert all(v<=0. or set(e)<=set(two)for e,v in h.items())
    smooth=len({e for pair in menu.exchanges(t)for e in pair})
    return t,(len(one),len(two),smooth,len(menu.entries))

def detail(b,u,t,B,r=MARGIN,audit=True,law='path'):
    names_menu=planner(b,'node')
    zz,left=evaluate_menu(names_menu,u,t,B,r,audit)
    chosen=tuple(i for i,j in zz)
    U=planner(b,'typed_tree',chosen)
    allscore=u+t
    p=None
    if law=='path':
        # Structural test independent of residuals.
        p=route_path(b,chosen,np.zeros_like(u))
    many=0;structure='tree'
    if p is not None:
        structure='path'
        if len(chosen)>7:
            many=1
            links=route_path(b,chosen,allscore)
            right=(len(U.entries),)*4
        else:
            f=paths(chosen,tuple(U.entries))
            assert f is not None
            one=f.query(u,B,0.,cushion=EPS);two=f.query(u,B,r,cushion=EPS)
            assert set(one)<=set(two)
            g={e:u[e]+(t[e]if e in one else 0.)for e in U.entries}
            links=f.rank(g)[0]
            if audit:
                assert links==route_path(b,chosen,allscore)
                v={e:u[e]+(t[e]if e in two else 0.)for e in U.entries}
                dg=f.objective(allscore,1,r);ds=f.objective(v,1,r)
                assert equal(dg,ds)
                assert all(e in two or dv==0. for e,dv in zip(U.entries,ds[3][0]))
            smooth=int(np.sum(np.any(f.X!=f.X[0],axis=0)))
            right=len(one),len(two),smooth,len(U.entries)
    else:
        links,right=evaluate_menu(U,u,t,B,r,audit)
        if links is None:structure='none'
    x=dict(zip(('act','teach','smooth','full'),map(sum,zip(left,right))))
    assert 0<=x['act']<=x['teach']<=x['smooth']<=x['full']
    x.update(node_a=left[0],node_l=left[1],node_s=left[2],node_n=left[3],edge_a=right[0],edge_l=right[1],
          edge_s=right[2],edge_n=right[3],act_free=int(not x['act']),teach_free=int(not x['teach']),
          charge_extra=int(x['teach']>x['act']),many=many,path=int(structure=='path'),infeasible=int(structure=='none'))
    return zz,links,x

def predict(b,z,law='path'):
    names=planner(b,'node').first(z);ns=tuple(i for i,_ in names)
    links=route_path(b,ns,z)if law=='path'else None
    if links is None:links=planner(b,'typed_tree',ns).first(z)
    return names,links
def correct(pair,ref):return int(pair==(ref['nodes'],ref['links']))

def compact(out):
    keys=('joint','tools','different','base','issued','net','act','teach','smooth','full','node_a','node_l','node_s','node_n',
         'edge_a','edge_l','edge_s','edge_n','act_free','teach_free','charge_extra','many','path','infeasible','rescue','harm')
    r={k:np.mean([z[k]for z in out])for k in keys}
    for a in ('act','teach','smooth'):r[a+'_frac']=r[a]/max(1.e-15,r['full'])
    for side in ('edge_','node_'):
        for a in ('a','l','s'):r[side+a+'_frac']=r[side+a]/max(1.e-15,r[side+'n'])
    r['premium']=r['teach_frac']-r['act_frac']
    r['n']=len(out)
    return r
def swept(v,external,cal,B,y,kind='std',r=MARGIN,audit=True,law='path'):
    for u,b in v.dev.items():
        cheap=external[u];raw=v.vals[u]
        t=squash(raw,cal,B,kind)
        zz,links,row=detail(b,cheap,t,B,r,audit,law)
        target=y[u];pair=(zz,links)
        base=predict(b,cheap,law)
        std=predict(b,raw+cheap,law)
        if audit:assert pair==predict(b,cheap+t,law)
        score=correct(pair,target);initial=correct(base,target)
        yield dict(uid=u,toolset=target['group'],size=b.n,**row,joint=score,tools=int(zz==target['nodes']),
              different=int(base!=pair),base=initial,issued=correct(std,target),net=correct(predict(b,raw,law),target),
              rescue=int(score and not initial),harm=int(initial and not score))

def model(m,alpha,practice,seed=286,tag='a',serve='both'):
    a=SimpleNamespace(model='olmo'+m,area=alpha,practice=practice,serve=serve,tag=tag,seed=seed)
    v=replay(a)
    return v,references(AREACODES[alpha],'dev',v.dev)
def run(m,alpha,practice,seed=286,tag='a',scope='main'):
    started=time.monotonic()
    v,y=model(m,alpha,practice,seed,tag)
    cal=moments(v.bs,v.plans,v.vals)
    z={k:np.zeros_like(a)for k,a in v.vals.items()}
    cheap=v.issued.scores(v.bs,v.book,v.dev,z)
    case=[];sm=[]
    label=f'screen292_{m}_{alpha}_{practice}_{seed}_{tag}_{scope}'
    print(label,len(v.dev),len(v.plans),cal,flush=True)
    for law in (['path','tree']if scope=='wide'else['path']):
        for kind in (['std','bound']if scope!='fast'else['std']):
            for B in ([.1,.25,.5,1.,2.,4.]if scope!='fast'else[.25,.5,1.]):
                fixed=dict(model=m,area=alpha,practice=practice,seed=seed,tag=tag,law=law,kind=kind,B=B)
                rows=list(swept(v,cheap,cal,B,y,kind,law=law))
                z=compact(rows)
                sm.append(dict(**fixed,**z))
                case.extend(dict(**fixed,**a)for a in rows)
                print(label,law,kind,B,*[round(z[k],4)for k in
                       ('joint','base','issued','net','act_frac','teach_frac','smooth_frac','act_free','teach_free')],
                       round(time.monotonic()-started,2),flush=True)
    save(OUT/(label+'_cases.csv'),case)
    save(OUT/(label+'_summary.csv'),sm)
    print('certified',label,len(case),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes');p.add_argument('areas');p.add_argument('methods',nargs='+')
    p.add_argument('--tag',default='a');p.add_argument('--seed',type=int,default=286)
    p.add_argument('--scope',default='main')
    args=p.parse_args()
    for m in args.sizes:
        for alpha in args.areas:
            for rule in args.methods:run(m,alpha,rule,args.seed,args.tag,args.scope)

