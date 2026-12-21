"""Re-render closed-loop states from prior certified trials. Reuse actions, never attribute them to the new prompts."""
import sqlite3,sys,os,time,json
import interactive888 as ex
from interactive888 import validation as judge,env,render,training,DOM,ROOT,hx,load,sha,put,FixedSize,Path,archive
def trip(s,tr):
    d=DOM[s];modes='P'if d=='shop'else'PH'
    a=env.options(d,'olmo7','U','1','7846567',modes)
    before=env.dest(a)/'graded.json';approval=load(before)
    root=env.root(a,approval['source'])
    assert approval['report']==sha(root/'complete.json')
    f=root/'rollouts.jsonl';assert sha(f)==load(root/'complete.json')['traces']
    system=render.Aids(d);pins=env.pins(d,'olmo7')
    membership={hx(x['goal'])for x in archive(d)},{hx(x['goal'])for x in system.bank}
    with f.open()as prior,env.environment(d)as(world,keys):
        offset,block=next(iter(env.slices(keys,d)))
        old=[]
        for k in block:
            v,x=json.loads(next(prior))
            assert v=='P'and x['case']==hx(k)
            old.append(x)
        def player(req,t):
            out={}
            for i,(msg,cap)in req.items():
                r=old[i]['path'][t]['reader'].copy()
                p=env.prepare(tr,msg)
                r.update(tokens=len(p),padded=len(p),digest=hx(p))
                out[i]=r,env.check(tr,msg,r,cap)
            return out
        new=ex.collect(world,block,system,tr,'L',player)
        recapture=ex.collect(world,block,system,tr,'L',judge.recorded(tr,new))
        assert hx(new)==hx(recapture)
        for k,x,y in zip(block,old,new,strict=True):
            r=ex.measure(d,k,y,'L',membership)
            assert r['attempts']==len(x['path'])
            for name in ('case','mission','first','score','win','end'):assert x[name]==y[name]
            for prev,now in zip(x['path'],y['path'],strict=True):
                for name in ('before','after','cmd','legal','same','native'):assert prev[name]==now[name]
                assert prev['reader']['seq']==now['reader']['seq']
                assert prev['reader']['digest']!=now['reader']['digest']
    return dict(d=d,source=sha(before),inputs=hx(pins),size=len(new),n=sum(len(y['path'])for y in new),render=hx(new))
def run():
    os.umask(0o077);tic=time.monotonic();tr=FixedSize(training.tokenizer('olmo7'));stats=[]
    for s in 'HGS':
        z=trip(s,tr);stats.append(z)
        print('verified',s,z['size'],z['n'],round(time.monotonic()-tic,1),flush=True)
    tr.check()
    print('passed',put(ex.OUT/'fixture.json',dict(job=os.environ['SLURM_JOB_ID'],source=sha(Path(__file__)),
       code=sha(Path(ex.__file__)),stats=stats)),flush=True)
if __name__=='__main__':run()
