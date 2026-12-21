"""315. Shorter teaching horizons with fresh neural scores. One process per agent and supplementary replays."""
import os
os.environ['OPENBLAS_CORETYPE']='HASWELL'
import sys,time,argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import credit_loop as base
from port_live import ROOT,read,write,sha,Scores,MODES,AREACODES
from api_bank import completed
def name(a):
    return f'live315_{a.size}_{a.area}_{a.policy}_{a.cost}_{a.seed}_{a.every}_{a.tag}'
def assets():
    return base.ingredients()+[ROOT/'src'/'revisit.py',ROOT/'notes'/'315_refresh_pre.md']
def bind(module):
    base.bind(module)
    module.ingredients=assets
    module.label=name
class Session:
    """Computations between the four publication steps. Preserve the original query and update format."""
    def __init__(self,d=None):
        self.d=d;self.info=[];self.trajectory=[]
        if d:
            self.saved=read(d/'updates315.json')
            assert sha(d/'done.json')==self.saved['done']
    def block(self,q,meta,result,idx):
        assert idx==len(self.info)and q.steps%q.every==0 and q.every%2==0
        self.meta,self.idx,self.plan=meta,idx,base.choose(q,meta,result,idx)
        self.info.append([]);self.trajectory.append([])
        return self.plan
    def capture(self,first,plan,q):
        block=plan['batches'][first:first+q.every]
        for j,b in enumerate(block):assert b['step']==first+j
        self.trajectory[-1].extend(block)
        return dict(batches=block)
    def finish(self):
        assert len(self.info)==4
        steps=[len(z)for z in self.trajectory]
        assert min(steps)==max(steps)
        val=write(self.d/'executed315.json',self.trajectory)
        return write(self.d/'updates315.json',dict(done=sha(self.d/'done.json'),extra=self.info,used=val))
class Train(Session):
    def __init__(self,mod):
        super().__init__()
        self.mod=mod
        self.fn=mod.train
        mod.choose=self.block
        mod.train=self.train
    def train(self,q,r,data,plan):
        assert plan is self.plan and q.size in ('1','7')
        d=ROOT/'runs'/(name(q)+'_'+os.environ['SLURM_JOB_ID'])
        assert d.is_dir()
        if self.d:assert self.d==d
        self.d=d
        def reader(keys,reason):
            messages=[self.mod.text(AREACODES[q.area],data['stream',u],*ij)for u,ij in keys]
            r.net.eval()
            return self.mod.fast(r,messages,q.batch)
        traces=[]
        for first in range(0,q.steps,q.every):
            if first:
                key=f'revisit{self.idx}_{first}'
                start=time.monotonic()
                x=r.counts.copy()
                cache=Scores(reader)
                review=base.refresh(q,self.meta,cache)
                plan=base.choose(q,self.meta,review,self.idx)
                y=r.counts.copy()
                rec=dict(start=first,scores=cache.save(d,key),plan=write(d/(key+'_plan.json'),plan),
                         step=y['steps'],seconds=time.monotonic()-start,tokens=y['eval']-x['eval'],padded=y['eval_padded']-x['eval_padded'])
                self.info[-1].append(rec)
                print('revised',self.idx,first,rec['scores']['n'],rec['tokens'],round(rec['seconds'],2),flush=True)
            traces.append(self.fn(q,r,data,self.capture(first,plan,q)))
        return np.concatenate(traces,axis=0)
class Check(Session):
    def __init__(self,mod,q):
        d=completed(name(q))
        super().__init__(d)
        self.mod=mod
        mod.choose=self.choose
        mod.replay=self.replay
    def choose(self,q,meta,result,idx):
        plan=self.block(q,meta,result,idx)
        self.capture(0,plan,q)
        records=self.saved['extra'][idx]
        assert len(records)==q.steps//q.every-1
        for k,rec in enumerate(records):
            first=(k+1)*q.every
            assert first==rec['start']and rec['step']==idx*q.steps+first
            key=f'revisit{idx}_{first}'
            info=rec['scores']
            replies=self.mod.verify_asset(self.d,info['returns'],key+'.npy',np.load)
            ledger=self.mod.verify_asset(self.d,info['lookup'],key+'.json')
            assert len(replies)==info['n']==sum(len(x['keys'])for x in ledger)
            slices=iter(ledger)
            n=0
            def issue(keys,reason):
                nonlocal n
                x=next(slices)
                assert x['name']==reason and x['keys']==[[u,*ij]for u,ij in keys]
                n+=len(keys)
                return replies[n-len(keys):n]
            cache=Scores(issue)
            review=base.refresh(q,meta,cache)
            expect=base.choose(q,meta,review,idx)
            saved=self.mod.verify_asset(self.d,rec['plan'],key+'_plan.json')
            base.validate(q,idx,saved,expect)
            assert saved['batches']==expect['batches']
            assert n==info['n']and len(cache.values)==n
            self.info[-1].append(rec)
            self.capture(first,saved,q)
        return plan
    def replay(self,x):
        v=self.fn(x)
        assert v.path==self.d
        assert self.saved['extra']==self.info
        executed=self.mod.verify_asset(self.d,self.saved['used'],'executed315.json')
        assert executed==self.trajectory
        costs=[]
        for stage,recs,batches in zip(v.stages,self.info,self.trajectory):
            assert len(batches)==v.q.steps
            keys=set();uids=set()
            for b in batches:
                for u,i,j in b['pairs']:
                    keys.update([(u,tuple(i)),(u,tuple(j))]);uids.add(u)
            stage.update(tasks=len(uids),prompts=len(keys),revisit=sum(z['scores']['n']for z in recs),
                       refresh_time=sum(z['seconds']for z in recs),refresh_tokens=sum(z['tokens']for z in recs))
            costs.extend(recs)
        probes=sum(z['scores']['n']for z in costs);tokens=sum(z['tokens']for z in costs)
        v.report['stream_tokens']+=tokens;v.report['probes']+=probes
        v.report.update(revisit=probes,refresh_time=sum(z['seconds']for z in costs),refresh_tokens=tokens)
        meta=read(self.d/'done.json')
        assert sum(c['tokens']for c in meta['costs']if c['reason']!='dev')+tokens==v.report['stream_tokens']
        print('confirmed',v.name,probes,tokens,flush=True)
        return v
def main():
    if sys.argv[1]=='check':
        import teach_grade as grade
        bind(grade)
        original=grade.replay
        for arg in sys.argv[2:]:
            m,a,k,c,t,s,h=arg.split(',')
            q=SimpleNamespace(size=m,area=a,policy=k,cost=c,tag=t,seed=int(s),every=int(h))
            env=Check(grade,q);env.fn=original
            grade.evaluate(q)
    else:
        import teach_loop as mod
        p=argparse.ArgumentParser(add_help=False)
        p.add_argument('--every',type=int,default=8)
        top,sys.argv[1:]=p.parse_known_args()
        q=base.config()
        q.every=top.every
        assert 0<q.every<q.steps and q.every%2==0 and q.steps%q.every==0
        bind(mod)
        env=Train(mod)
        mod.run(q)
        print('sealed',name(q),env.finish(),flush=True)
if __name__=='__main__':main()
