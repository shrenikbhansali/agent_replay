"""Choose neural modules from experience alone and only then inspect held-out workflow metrics."""
import argparse,time,json
import numpy as np
from dataclasses import dataclass
from rule_program import apply,derive,build,similarity
from compiled_rules import rulebook
from profile_report import trained
from archive_graph import frozen,score,checks,summarize
from archive_fit import lse
from agent_signals import problem
from graph_engine import references,AREACODES,planner,route_path
from graph_store import OUT
from graph_tasks import hashid
from api_report import save
MODES=('node','typed_tree')
def stats(p,z,t=.3):
    n=len(p.uids)
    loss,f=lse(z,p.cases,n,t)
    cnt=np.bincount(p.cases,minlength=n)
    miss=np.bincount(p.cases[z>.5+1.e-10],minlength=n)
    tied=np.bincount(p.cases[z>=.5-1.e-10],minlength=n)
    return dict(loss=loss/n,mass=float(f.sum()/n),strict=float((tied==0).mean()),n=len(cnt),
        win=float((miss==0).mean()),errors=float((z>.5+1.e-10).mean()),gap=float(np.mean(z)-.5),scale=float(z.std()))
def merge(boards,values,choice):
    a,b=[values[k]for k in choice]
    out={}
    for u,b0 in boards.items():
        x=b[u].copy();np.fill_diagonal(x,np.diag(a[u]))
        out[u]=x
    return out
def parts(plans):
    hold={u:p for u,p in plans.items()if int(hashid('release288|'+u),16)%5==0}
    learn={u:p for u,p in plans.items()if u not in hold}
    assert len(hold)>0 and len(learn)>0 and len(hold)+len(learn)==len(plans)
    return learn,hold
def summary2(z,bs,truth,vals):
    out={}
    for mode in MODES:
        p=problem(bs,truth,mode)
        out[mode]=stats(p,p.gaps(vals))
        gen=[]
        for u,row in truth.items():
            b=bs[u]
            if mode=='node':
                plan=planner(b,'node').first(vals[u]);wanted=row['nodes']
            else:
                k=sorted(i for i,j in row['nodes'])
                plan=route_path(b,k,vals[u])
                if plan is None:plan=planner(b,'typed_tree',k).first(vals[u])
                wanted=row['links']
            gen.append(plan==wanted)
        out[mode]['correct']=float(np.mean(gen))
    return out
class Experiment:
    def __init__(self,bs,plans,dev,raw):
        self.bs,self.plans,self.dev,self.raw=bs,plans,dev,raw
        self.book={u:rulebook(b,area=self.area)for u,b in bs.items()}
        self.train,self.valid=parts(plans)
        self.test={u:bs[u]for u in self.valid}
        self.F,self.A=build(bs,plans,self.book)
        self.sub,self.subA=build(bs,self.train,self.book)
        self.K=similarity(bs,plans,dev)[1];self.k=similarity(bs,self.train,self.test)[1]
        self.probes={};self.actual={};self.corrected={};self.values={}
    def fit(self,tag,z):
        bs,book=self.bs,self.book
        whole=derive(self.F,book,self.A,z)
        small=derive(self.sub,book,self.subA,z)
        trial=apply(self.test,z,book,small.artifacts(),*small.fields(self.k))
        metrics=summary2(tag,self.test,self.valid,trial)
        prior=summary2(tag,self.test,self.valid,z)
        out={}
        for mode,q in whole.models.items():
            p=self.F[mode].p
            g=p.gaps(z)
            e=stats(p,g)
            mat=metrics[mode]
            out[mode]=dict(loss=q.stats['prim'],upper=q.stats['replay'],lower=q.stats['dual'],
                  active=q.stats['edits'],scale=e['scale'],mean_gap=e['gap'],raw_loss=e['loss'],raw_win=e['win'],
                  val=mat['loss'],val_win=mat['win'],val_true=mat['correct'],val_scale=mat['scale'],
                  vplain=prior[mode]['loss'],val_plain=prior[mode]['correct'],
                  price=q.stats['penalty'],norm=q.stats['hilbert'])
        self.probes[tag]=out
        self.corrected[tag]=whole
        self.actual[tag]=apply(self.dev,z,book,whole.artifacts(),*whole.fields(self.K))
        self.values[tag]=z
    def mix(self,z,alpha):
        return {u:self.raw[u]*(1.-alpha)+alpha*z[u]for u in self.bs}
    def decisions(self):
        choices=list(self.probes)
        assert choices[:3]==['prior','zero','new']
        def sel(col,cand,sign=1):
            return [min(cand,key=lambda t:sign*self.probes[t][s][col])for s in MODES]
        for k in choices:yield k,[k,k]
        yield 'cert',['new'if self.probes['new'][s]['upper']<self.probes['prior'][s]['lower']else'prior'for s in MODES]
        yield 'paired',sel('val',['prior','new'])
        yield 'raw_criterion',sel('raw_loss',['prior','new'])
        yield 'val_criterion',sel('vplain',['prior','new'])
        yield 'all',sel('loss',choices[:3])
        yield 'valid',sel('val',choices[:3])
        yield 'success',sel('val_true',choices[:3],-1.)
        # Both compete with an agent given the same choice of a scalar shrinkage applied to the proposal.
        yield 'grid',sel('loss',choices)
        yield 'vgrid',sel('val',choices)
        for name,col in [('one','loss'),('noneighbor','val')]:
            t=min(choices[:3],key=lambda k:sum(self.probes[k][s][col]for s in MODES))
            yield name,[t,t]
    def derivatives(self):
        ds={}
        for s in MODES:
            p=self.F[s].p
            g=p.gaps(self.raw)
            gap=p.gaps(self.values['new'])-g
            old=self.corrected['prior'].models[s]
            new=self.corrected['new'].models[s]
            dot=float(gap@old.external.flow/len(p.uids))
            right=float(gap@new.external.flow/len(p.uids))
            diff=new.stats['prim']-old.stats['prim']
            assert dot-1.e-5<=diff<=right+1.e-5,(s,dot,diff,right)
            ds[s]=dict(slope=dot,end_slope=right,full=diff)
        return ds
def evaluate(m,a,methods,seed=279,tag='a',grid=False):
    start=time.monotonic()
    bs,dev,raw,lex,plans=frozen(m,a,'base',seed,tag)
    area=AREACODES[a]
    class Work(Experiment):pass
    Work.area=area
    x=Work(bs,plans,dev,raw)
    x.fit('prior',raw)
    x.fit('zero',{u:np.zeros_like(v)for u,v in raw.items()})
    print('initialized',m,a,len(plans),len(x.valid),round(time.monotonic()-start,1),flush=True)
    for method in methods:
        actual,report=trained(m,a,method,seed,tag,plans,raw)
        x.fit('new',actual)
        if grid:
            for gamma in (.125,.25,.5,.75):
                x.fit('mix'+str(gamma),x.mix(actual,gamma))
            for gamma in (.125,.25,.5):
                x.fit('shrink'+str(gamma),{u:actual[u]*gamma for u in bs})
        dc=list(x.decisions())
        diagnostic=x.derivatives()
        head=f'release288_{m}_{a}_{tag}_{seed}_{method}'+('_grid'if grid else'')
        f=dict(size_model=m,area=a,tag=tag,seed=seed,method=method)
        probes=[dict(**f,candidate=k,mode=mode,**row,**diagnostic[mode])for k,t in x.probes.items()for mode,row in t.items()]
        save(OUT/(head+'_probes.csv'),probes)
        # Freeze the prospective choice of deployment per channel before accessing any dev answers.
        save(OUT/(head+'_choices.csv'),[dict(**f,rule=name,names=i,links=j)for name,(i,j)in dc])
        y=references(area,'dev',dev)
        base=checks(dev,y)
        bydeploy={};summary=[];cases=[]
        for name,(i,j)in dc:
            policy=i,j
            if policy not in bydeploy:
                corrected=merge(dev,x.actual,policy)
                bydeploy[policy]=score(dev,y,corrected)
            rows=bydeploy[policy]
            setting=dict(**f,rule=name,names=i,links=j)
            summary.append(dict(**setting,**summarize(rows)))
            cases.extend(dict(**setting,**lab,**row)for lab,row in zip(base,rows))
        save(OUT/(head+'_summary.csv'),summary);save(OUT/(head+'_cases.csv'),cases)
        print('validated',head,*[z['rule']+'='+z['names'][0]+z['links'][0]+'%.1f'%(z['joint']*100)for z in summary if z['rule']in
            ('prior','zero','new','all','valid','success','cert','grid','vgrid')],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',choices=['1','7'])
    p.add_argument('area',choices=['m','h'])
    p.add_argument('methods',nargs='+')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--tag',default='a')
    p.add_argument('--grid',action='store_true')
    q=p.parse_args()
    evaluate('olmo'+q.m,q.area,q.methods,q.seed,q.tag,q.grid)
