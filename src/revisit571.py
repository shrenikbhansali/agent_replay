"""Replay learning requests with a fully frozen agent. Direct self-retrieval is suppressed."""
import sqlite3,sys,os,time,collections
from types import SimpleNamespace as NS
import field568 as field
from field568 import own,up,flow,deploy,src,DS,t,ROOT,Path,load,put,sha,hx
from own560 import panel,core,json
DOC=ROOT/'notes/571_pre.md'
OUT=ROOT/'results/program/571'
def config(m,draw,order,initial,arm,last,blocks):
    assert arm in ('F','U','G','N','E','M','K')and last.isdecimal()
    assert blocks in (('23','456')if arm=='F'else ('123','456'))
    a=up.config(m,draw,order,'U',initial)
    a.arm=arm;a.last=last;a.blocks=blocks
    return a
def name(a):return '_'.join(['revisit571',a.m,a.draw,a.order,a.arm,a.blocks])
def raw(a,job):return ROOT/'runs'/(name(a)+'_'+job)
def dest(a):return OUT/a.m/('bank'+a.draw)/a.order/a.arm/a.blocks
def pins(m):
    sig=field.pins(m)
    for v in (DOC,Path(__file__)):sig['files'][str(v.resolve().relative_to(ROOT))]=sha(v)
    return sig
def install(a):
    if a.arm=='F':
        c=own.config(a.m,a.draw,a.order,a.initial,'S','0','0')
        wp,op,mem,pin=own.install(c,a.last)
        assert wp==up.start(a)[0]and hx((op,mem))==hx(own.first())
    else:
        c,j,z=field.history(a.m,a.draw,a.order,a.arm,a.last)[6]
        wp,op,mem,pin=own.install(c,j)
        assert c.initial==a.initial and z==pin
    return wp,op,mem,dict(receipt=pin,net=sha(wp),rules=hx(op),memory=hx(mem))
class Query(flow.Without,deploy.Query):
    """Exclude before the neighbor cutoff and retain the validated trace."""
class Masked(deploy.Route):
    def __init__(self,d,op,mem,verify):
        super().__init__(d,op,mem,'D',verify)
        if self.query is not None:self.query=Query(d,mem)
        self.data=mem;self.lookup={k:i for i,k in enumerate(flow.memory_keys(mem))}
        assert len(self.lookup)==len(mem)
        self.tested=set()
    def execute(self,env,keys,tr,call,collect=None):
        self.ids={};self.omissions=[self.lookup.get(hx(k))for k in keys]
        rows=super().execute(env,keys,tr,call,collect)
        assert len(self.ids)==len(keys)
        for row,omit in zip(rows,self.omissions):
            assert omit==self.lookup.get(row['case'])
            assert all(i!=omit for v in row['path']for i,j in v['access']['neighbors'])
        return rows
    def propose(self,rules,observation):
        desc,(q,obs,past)=observation
        tag=id(past)
        if not past:
            assert tag not in self.ids
            self.ids[tag]=len(self.ids)
        idx=self.ids[tag];omit=self.omissions[idx]
        if self.query is not None:self.query.omit=omit
        z=super().propose(rules,observation)
        if self.trace and self.query is not None and omit is not None and omit not in self.tested:
            independent=flow.memory.Memory(self.d,self.data,skip=[omit])
            ms=flow.grow.extend(independent,q,obs,past,desc)
            alt=flow.grow.extend(self.query,q,obs,past,desc)
            assert ms==alt and z==flow.c.propose(rules,ms)
            assert all(i!=omit for i,j,cmd,opts in independent.rows)
            assert [self.query.rows[k]for k in self.query.neighbors]==[independent.rows[k]for k in independent.rank(q,obs,past,desc)]
            self.tested.add(omit)
        return z
def ref(a,job):
    path=raw(a,job)
    v=load(path/'complete.json')
    assert v['job']==job and load(path/'args.json')==vars(a)
    assert v['pins']==pins(a.m)and sha(path/'source.tar.gz')==v['code']
    assert sha(path/'plays.jsonl')==v['actions']
    env=load(path/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==8 and env['target']=='full'
    return v
def run(mode,*args):
    own.prepare()
    verify=mode=='grade';assert verify or mode=='play'
    if verify:job,*args=args
    else:job=os.environ['SLURM_JOB_ID']
    a=config(*args);path=raw(a,job);tic=time.monotonic()
    wp,op,mem,proof=install(a);sig=pins(a.m)
    if verify:
        cert=ref(a,job);assert cert['proof']==proof
        tr=panel.FixedSize(t.tokenizer(a.m));call=None
    else:
        import torch
        from schoollm import loadweights
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        path.mkdir(exist_ok=False,parents=True)
        archive=panel.snapshot(path,sig);put(path/'args.json',vars(a))
        r=t.actor(a.m,path,a.seed,a.lr);loadweights(r,wp)
        r.net.eval();tr=r.tok;call=core.modelcall(r)
    file=path/'plays.jsonl'
    logs={};timings={};stats=[];frames={}
    with file.open('r'if verify else 'x')as f:
        for d in DS:
            groups={b:src.frame.requests(d,a.order,int(b))for b in a.blocks}
            keys=sum((list(xs)for xs in groups.values()),[])
            assert len(set(keys))==len(keys)==len(groups)*src.frame.SHAPE[d][0]
            router=Masked(d,op[d],mem[d],verify);total=collections.Counter()
            with src.live(d,keys)as env:
                for b,part in groups.items():
                    start=time.monotonic();label=d+b;charge=collections.Counter();startstates=[]
                    for off,cases in core.slices(part,d):
                        if verify:
                            held=[]
                            for k in cases:
                                domain,stage,x=json.loads(next(f))
                                assert domain==d and stage==b and x['case']==hx(k)
                                held.append(x)
                            call=panel.validation.recorded(tr,held)
                        out=router.execute(env,cases,tr,call)
                        if verify:assert hx(held)==hx(out)
                        for k,x,omit in zip(cases,out,router.omissions):
                            assert x['case']==hx(k)
                            startstates.append([x['case'],x['first'],x['mission']])
                            if a.arm=='F':assert omit is None
                            if verify:
                                v=panel.validation.measure(d,k,x,'H',(set(),set()))
                                v.pop('new');v.pop('unseen_success')
                                stats.append(dict(domain=d,stage=int(b),**v,masked=int(omit is not None),
                                      case_actions=sum(int(v['access']['fired'])for v in x['path']),
                                      lookups=sum(int(bool(v['access']['neighbors']))for v in x['path'])))
                                if omit is not None and router.query is not None:assert omit in router.tested
                            else:print(json.dumps([d,b,x],ensure_ascii=False,separators=(',',':'),allow_nan=False),file=f)
                        charge.update(panel.charge(out))
                        if not verify:f.flush()
                        print('verified'if verify else'played',label,off+len(cases),round(time.monotonic()-tic,1),flush=True)
                    assert charge['n']==len(part)
                    logs[label]=dict(charge);total.update(charge)
                    frames[label]=hx(startstates);timings[label]=time.monotonic()-start
            src.finished(d,env,total['n'],total['decisions'],total['ended'])
        if verify:assert not f.read().strip()
    assert sig==pins(a.m)and sha(wp)==proof['net']and hx(mem)==proof['memory']and hx(op)==proof['rules']
    if verify:
        tr.check();assert len(stats)==400*len(a.blocks)
        assert cert['frames']==frames and cert['log']==logs
        folder=dest(a);folder.mkdir(exist_ok=False,parents=True)
        print('locked',put(folder/'graded.json',dict(job=job,verify=os.environ['SLURM_JOB_ID'],config=vars(a),
                  source=sha(path/'complete.json'),file=put(folder/'stats.json',stats),time=time.monotonic()-tic)))
    else:
        print('sealed',put(path/'complete.json',dict(job=job,pins=sig,proof=proof,frames=frames,log=logs,code=archive,
                           actions=sha(file),times=timings,time=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
