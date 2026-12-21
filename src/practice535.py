"""Common external history. Practice decisions sampled uniformly or based on execution by a learned policy."""
import sqlite3,sys,os,collections,time,math
from types import SimpleNamespace as NS
import induce534 as compiler
from record531 import ROOT,Path,sha,hx,load,put,json,read,folder
from generate526 import chat,prepare,actor
from train500 import learn,batchcost
import open526,open527
OUT=ROOT/'results/program/535'
PLAN=ROOT/'notes/535_pre.md'
BUDGET=dict(home=576,grid=336,shop=144)
ARMS=('U','R','C','A')
NAMES=('olmo7','olmo1','zd','olmo13')
def files(m):
    fs=[Path(__file__),PLAN,ROOT/'env'/(m+'.json'),*open526.basefiles(),
        *[ROOT/'src'/(s+'.py')for s in ('open526','open527','trace499','schoollm','train500','procedure519','rooms518',
          'shop525','shop_action','shop_world','record531','induce534','bind515','panel500','skill510')],
        *[compiler.OUT/(d+'.json')for d in BUDGET]]
    assert len(set(p.name for p in fs))==len(fs)
    return fs
def opts(m,v,draw):
    assert m in NAMES and v in ARMS and int(draw)>=1
    return NS(m=m,v=v,draw=str(draw),seed=10534+int(draw),batch=16,passes=2,lr=.0001,rank=8)
def name(a):return 'practice535_'+a.m+'_'+a.v+'_'+a.draw
def tokenizer(m):
    from transformers import AutoTokenizer
    assert m in NAMES
    t=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    if t.pad_token_id is None:t.pad_token=t.eos_token
    return t
def archive(d,verify=False):
    rows=[e for e in read(d)if e['approved']]
    doc=load(compiler.OUT/(d+'.json'));assert doc['pins']==compiler.pins(d)and doc['data']==hx(rows)
    if verify:
        z=compiler.compile_bank(d)
        assert all(v==doc[k]for k,v in z.items())
    return rows,doc
def question(tr,d,goal,obs,menu,past):
    if d=='shop':
        return open527.message(tr,goal,[obs,menu,0,False],past)[0]
    allowed=compiler.menus(d,goal,obs,menu,past)
    if d=='home':
        states=[v['obs']for v in past]+[obs]
        g=NS(goal=goal,initial=states[:1],moves=[[v['cmd'],None,None,s]for v,s in zip(past,states[1:])])
        msg=open526.msg(g)
        short=msg.split('\nGive only the single next game command')[0]
        return short+'\nAvailable commands: '+' | '.join(allowed)+'\nGive only the single next game command on one line, without explanation.'
    assert d=='grid'
    q=('You control a robot. Complete the mission with as few moves as possible. '
        'Your view is relative to the direction you face. You may need to turn to find the target. '
        'Choose exactly one available action. Copy its full text, including any color or number, without explanation.')
    return q+'\nMission: '+goal+'\nPrevious actions: '+(' | '.join(v['cmd']for v in past)or 'none')+(
        '\nCurrent view: '+obs.strip()+'\nAvailable actions: '+' | '.join(allowed)+'\nMission: '+goal+'\nWrite only the next action.')
def samples(tr,d,bank,doc):
    index={(v['i'],v['j']):v['fired']for v in doc['results']}
    assert len(index)==sum(len(g['steps'])for g in bank)
    for i,g in enumerate(bank):
        past=[]
        for j,r in enumerate(g['steps']):
            cmd=r['cmd'];obs=r['obs'];menu=r['menu'];key=d+'/'+str(i)+'/'+str(j)
            msg=question(tr,d,g['goal'],obs,menu,past)
            yield key,msg,cmd,index[i,j],r['role']
            past.append(dict(obs=obs,menu=menu,cmd=cmd))
def examples(tr,verify=False):
    from schoollm import tokenize
    data={};index={}
    for d in BUDGET:
        samples_d=list(samples(tr,d,*archive(d,verify)))
        rows=tokenize(tr,[(k,text,cmd)for k,text,cmd,f,role in samples_d])
        for (k,msg,cmd,f,role),row in zip(samples_d,rows):
            assert k==row[0]and k not in data and len(row[1])<=3400
            data[k]=row;index[k]=dict(d=d,f=f,role=role,x=len(row[1]),y=len(row[2]))
    return data,index
def select(a,index):
    out={}
    for d,n in BUDGET.items():
        who=lambda k: hx([a.seed,'select',k])
        keys=[k for k,x in index.items()if x['d']==d]
        if a.v=='R':keys=[k for k in keys if not index[k]['f']]
        assert len(keys)>=n
        if a.v=='C':keys.sort(key=lambda k:(-index[k]['f'],who(k)))
        else:keys.sort(key=who)
        out[d]=keys if a.v=='A'else keys[:n]
    return out
def plan(a,index):
    use=select(a,index);stages=[]
    for j in range(a.passes):
        keys=sorted(sum(list(use.values()),[]),key=lambda k:hx([a.seed,'practice',j,k]))
        stages.extend(keys[t:t+a.batch]for t in range(0,len(keys),a.batch))
    return stages
def show(keys,index):
    rs=[index[k]for k in keys]
    return dict(n=len(rs),episodes=len({k.split('/')[1]for k in keys}),covered=sum(r['f']for r in rs),
        roles=dict(collections.Counter(r['role']for r in rs)),x=sum(r['x']for r in rs),y=sum(r['y']for r in rs),
        max_x=max(r['x']for r in rs),max_y=max(r['y']for r in rs))
def stats(a,data,index):
    pick=select(a,index);by={d:show(keys,index)for d,keys in pick.items()}
    steps=plan(a,index)
    cost=collections.Counter()
    for batch in steps:cost.update(batchcost([data[k]for k in batch]))
    return dict(order=hx(steps),steps=len(steps),by=by,cost=dict(cost))
def audit(m,draw):
    tr=tokenizer(m)
    tic=time.monotonic();data,index=examples(tr,True)
    out={};overlap={};seen={}
    for v in ARMS:
        a=opts(m,v,draw)
        out[v]=stats(a,data,index)
        mask={d:set(l)for d,l in select(a,index).items()}
        for w,mk in seen.items():overlap[w+v]={d:len(mask[d]&mk[d])for d in BUDGET}
        seen[v]=mask
        print(v,out[v],flush=True)
    assert out['R']['steps']==out['U']['steps']==out['C']['steps']==132 and out['A']['steps']==326
    print('done',put(OUT/(m+'_'+draw+'.json'),dict(pins={p.name:sha(p)for p in files(m)},index=hx(index),data=hx(data),
          overlap=overlap,arms=out,job=os.environ['SLURM_JOB_ID'],time=time.monotonic()-tic)))
def audited(a,tr):
    audit=OUT/(a.m+'_'+a.draw+'.json')
    meta=load(audit);assert meta['pins']=={p.name:sha(p)for p in files(a.m)}
    data,index=examples(tr)
    assert hx(data)==meta['data'] and hx(index)==meta['index']and stats(a,data,index)==meta['arms'][a.v]
    return data,plan(a,index),sha(audit)
def check(a,data,order,records):
    from schoollm import adjust
    assert len(records)==len(order)
    for j,(keys,z)in enumerate(zip(order,records)):
        cost=batchcost([data[k]for k in keys])
        assert z['keys']==keys and all(z[k]==v for k,v in cost.items())
        assert z['lr']==adjust(j,len(order),a.lr)and all(math.isfinite(z[k])for k in ['loss','grad'])
def run(m,v,draw):
    from lmcore import now,make_run
    from schoollm import save,verify
    import torch
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    a=opts(m,v,draw);start=now();d=make_run(name(a),a,files(m))
    r=actor(m,d,a.seed,a.lr)
    data,order,pin=audited(a,r.tok);tic=now()
    initial=verify(r,[data[k]for k in order[0]])
    print('start',len(data),len(order),pin[:12],initial,round(now()-start,2),flush=True)
    trace=learn(r,data,order,a);check(a,data,order,trace)
    duration=now()-tic
    print('trained',len(order),duration,trace[0]['loss'],trace[-1]['loss'],flush=True)
    adapter=save(r,d/'adapter.safetensors')
    doc=dict(job=os.environ['SLURM_JOB_ID'],audit=pin,trace=put(d/'trace.json',trace),network=adapter,
        train=duration,wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20,initial=initial)
    print('done',put(d/'complete.json',doc))
def receipt(a,job,tr=None):
    d=ROOT/'runs'/(name(a)+'_'+job);doc=load(d/'complete.json')
    assert load(d/'args.json')==vars(a)and doc['job']==job
    assert doc['network']==sha(d/'adapter.safetensors')and doc['trace']==sha(d/'trace.json')
    assert load(d/'hashes.json')=={p.name:sha(p)for p in files(a.m)}
    assert all(sha(d/'code'/p.name)==sha(p)for p in files(a.m))
    meta=load(d/'environment.json')
    assert meta['model']==load(ROOT/f'env/{a.m}.json')and meta['seed']==a.seed and meta['rank']==a.rank and meta['target']=='full'
    assert doc['audit']==sha(OUT/(a.m+'_'+a.draw+'.json'))
    if tr:
        data,order,pin=audited(a,tr);check(a,data,order,load(d/'trace.json'))
    return d
if __name__=='__main__':
    os.umask(0o077);{'audit':audit,'fit':run}[sys.argv[1]](*sys.argv[2:])

