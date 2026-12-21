"""Recreate stage choices and executable lists from a closed update on CPU."""
import sqlite3,sys,os,time,collections,math
import update556 as up
from update556 import ROOT,Path,sha,hx,put,load,parser,flow,DS,t,grow,src
DOC=ROOT/'notes/557_pre.md'
def checksum(a):return {p.name:sha(p)for p in [DOC,Path(__file__),*up.files(a.m)]}
def locked(a,job):
    parser.prepare()
    d=up.path(a,job);origin=up.folder(a)/'checked.json';z=load(origin);p=load(d/'complete.json')
    assert z['complete']==sha(d/'complete.json')and z['proof']==checksum(a)
    assert z['job']==p['job']==job and p['lock']==sha(up.mesh(a))
    assert len(z['stages'])==len(p['steps'])==6
    return d,sha(origin)
def asset(a,job,stage):
    root,pin=locked(a,job);end=load(root/'complete.json')
    assert type(stage)==int and 0<=stage<=6
    if stage==0:
        wt,src=up.start(a);assert src==end['source']
        return wt,up.base(a),pin
    where=root/str(stage);cert=where/'receipt.json'
    assert sha(cert)==end['steps'][stage-1]
    v=load(cert);assert v['stage']==stage
    wt=where/'adapter.safetensors';code=where/'list.json'
    assert v['net']==sha(wt)and v['policy']==sha(code)
    return wt,load(code),pin
def setup(a,job):
    parser.prepare()
    root=up.path(a,job)
    lock=load(root/'complete.json')
    assert lock['job']==job and lock['pins']==up.pins(a.m)
    assert lock['lock']==sha(up.mesh(a))and lock['source']==up.start(a)[1]
    assert lock['initial']==hx(up.base(a))and len(lock['steps'])==6
    assert load(root/'args.json')==vars(a) and load(root/'hashes.json')==up.pins(a.m)
    for name,digest in lock['pins'].items():assert sha(root/'code'/name)==digest
    env=load(root/'environment.json')
    assert env['rank']==a.rank and env['seed']==a.seed and env['model']==load(ROOT/f'env/{a.m}.json') and env['target']=='full'
    assert math.isfinite(lock['verify']) and lock['verify']<.025
    return root,lock
def inspect_votes(d,past,mem,rows):
    # Recompute a known shared episode after removing all its actions physically.
    overlap=sorted(set(flow.memory_keys(mem))&{r['case']for r in rows if r['prior']})
    if not overlap:return 0
    ix=flow.index(past);case=overlap[0]
    held=ix[case];ref=flow.memory.Memory(d,[x for x in mem if x['case']!=case])
    rows={r['j']:r for r in rows if r['case']==case}
    done=[]
    for j,v in enumerate(held['steps']):
        x=flow.core.state(v['obs'],v['menu'],0,False)
        if j in rows:
            base=flow.BASIC(d,held['goal'],x,done)
            guards,sel,_=grow.extend(ref,held['goal'],v['obs'],done,base)
            assert sorted(guards)==rows[j]['guard'] and sel==rows[j]['sel']
        done.append(dict(obs=v['obs'],menu=v['menu'],cmd=v['cmd']))
    return len(rows)
class Rebuild:
    def __init__(self,a):
        self.a=a;self.tr=t.tokenizer(a.m);self.history={};self.fresh={};self.replay={};self.memory={}
        self.visits={d:set()for d in DS};self.checks=0
        for d in DS:
            self.fresh[d]=flow.index(src.history(d))
            self.history[d],_,self.replay[d],self.memory[d]=flow.init(d,a.draw)
    def recover(self,block,stage):
        for d in DS:
            ids=[hx(k)for k in src.frame.requests(d,self.a.order,stage)]
            assert not self.visits[d]&set(ids)
            self.visits[d].update(ids);fresh=[self.fresh[d][k]for k in ids]
            old=self.history[d];mem=self.memory[d]
            self.checks+=inspect_votes(d,old,mem,block[d]['rows'])
            raw,self.replay[d],self.memory[d]=flow.packet(d,old,fresh,self.replay[d],mem,self.a.draw,self.tr,True)
            assert hx(raw)==hx(block[d])
            self.history[d]=old+flow.approved(fresh)
            if stage==6:assert self.visits[d]==set(self.fresh[d])
def check(a,stage,block,previous,where,pin):
    out=load(where/'receipt.json')
    assert sha(where/'receipt.json')==pin and out['stage']==stage
    assert out['data']==hx(block)and out['previous']==hx(previous)
    assert out['net']==sha(where/'adapter.safetensors')
    files={}
    for name,key in zip(('pre','post','selected','trace','list'),('pre','post','selected','trace','policy')):
        f=where/(name+'.json')
        assert sha(f)==out[key]
        files[name]=load(f)
    rows,data=up.variables(block)
    values=up.proxy(data,files['pre']);post=up.proxy(data,files['post'])
    from schoollm import stepsizes
    charge=sum(len(z)*(max(len(x)+len(y)for k,x,y in z)-1)for z in stepsizes(
        sorted(data.values(),key=lambda row:len(row[1])+len(row[2])),14336))
    assert files['pre']['padded']==files['post']['padded']==charge
    batches,selected,info=up.choices(a,stage,rows,values,previous)
    assert files['selected']==selected and out['tables']==hx(info)
    t.check(a,data,batches,files['trace'])
    current=up.calibrate(block,post)
    assert current==files['list']
    for key,hist,op in [('before',values,previous),('interim',post,previous),('after',post,current)]:
        assert up.describe(block,hist,op)==out[key]
    paid=collections.Counter()
    for x in files['trace']:paid.update({k:x[k]for k in ('n','inp','out','padded')})
    kept=[];nums={};pairs={}
    for label,z in selected.items():
        d=label[:-1];part=int(label[-1]);picks=z['keys']
        assert set(rows[k]['domain']for k in picks)<={d}and set(rows[k]['prior']for k in picks)<={part}
        assert z['unique']==min(z['n'],z['available'])
        nums[label]={k:v for k,v in z.items()if k!='keys'}
        kept.extend(picks);pairs[label]=hx(picks)
    assert collections.Counter(sum(batches,[]))==collections.Counter(kept*a.passes)
    if a.policy!='A':
        assert len(batches)==48 and len(kept)==384 and paid['n']==768
        assert sum(rows[k]['prior']for k in kept)==(0 if a.policy=='N'else 96)
    return current,dict(step=stage,score=2*charge,pre=out['pre'],samples=pairs,choices=nums,
                        weight=out['net'],policy=out['policy'],time=out['time'],**paid)
def run(job,*args):
    start=time.monotonic()
    a=up.config(*args);root,lock=setup(a,job)
    audit=Rebuild(a)if a.policy=='U'else None
    previous=up.base(a)
    steps=[];old=None
    for i in range(1,7):
        block=up.block_at(a,i)
        if audit is not None:audit.recover(block,i)
        if old is not None:
            for d,z in block.items():
                f=old[d]['info'];q=z['info']
                assert f['after']==q['before']and f['final']==q['initial']
                assert hx(f['retained'])==q['reservoir']
        previous,p=check(a,i,block,previous,root/str(i),lock['steps'][i-1]);steps.append(p);old=block
        print('verified',i,p['n'],p['padded'],p['score'],round(time.monotonic()-start,1),flush=True)
    if audit:assert audit.checks>0
    dest=up.folder(a);dest.mkdir(exist_ok=False,parents=True)
    proof=put(dest/'checked.json',dict(complete=sha(root/'complete.json'),proof=checksum(a),job=job,
        validator=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-start,stages=steps,masked=audit.checks if audit else 0))
    for stage in range(7):assert asset(a,job,stage)[2]==proof
    print('done',proof)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
