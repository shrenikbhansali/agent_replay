"""One shared BabyAI checkpoint. Four deterministic practice policies from it."""
import sqlite3,sys,os,time
import address794 as src
from address794 import ROOT,Path,hx,sha,put,load,config,VIEWS,VARIANTS,t,panel,gen,env
OUT=ROOT/'results/program/795'
def folder(m,form,j):return ROOT/'runs'/('_'.join(('fit795',m,form,j)))
def dest(m,form):return OUT/m/form
def weight(d,v):return d/(v+'.safetensors')
def pins(m):
    z=src.pins(m);p=src.loc(m)
    assert load(p)['pins']==z
    for f in [Path(__file__),p]:
        z['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return z
def origin(m,form,j):
    d=folder(m,form,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(m)and z['config']==vars(config(m,form,'0'))
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env0=load(d/'environment.json')
    assert env0['model']==load(ROOT/'env'/(m+'.json'))and env0['rank']==8 and env0['target']=='full'and env0['seed']==src.SEED
    assert z['proof']==sha(d/'practice.json')and set(z['adapters'])==set(('0',)+VARIANTS)
    assert all(z['adapters'][v]==sha(weight(d,v))for v in z['adapters'])
    return d,z
def access(m,form):
    receipt=dest(m,form)/'checked.json';check=load(receipt)
    d,z=origin(m,form,check['job'])
    assert sha(d/'sealed.json')==check['digest']and z['bills']==check['bills']
    return d,z,sha(receipt)
def run(mode,*args):
    j=job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    assert mode in ('train','verify')
    if mode=='verify':j,*args=args
    m,form=args
    a=config(m,form,'0');sig=pins(m);plan=load(src.loc(m))
    if mode=='train':
        import torch
        from schoollm import save,verify,loadweights
        from safetensors.torch import load_file
        d=folder(m,form,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(p,q)for p,q in zip(r.params,r.initial))
        trace={};adapters={}
    else:
        d,z=origin(m,form,j);trace=load(d/'practice.json');tr=panel.FixedSize(t.tokenizer(m));adapters=z['adapters']
    assert src.inventory()==plan['programs']
    bills={}
    for i,variants in enumerate((('0',),VARIANTS)):
        base=src.cache(tr,i)
        for v in variants:
            x='B'if v=='0'else v
            table,steps,budget=src.prepare(tr,i,x,form,base)
            assert plan['history'][form][i][x]==budget
            start='base'if not i else adapters['0']
            if mode=='train':
                if i:
                    p=weight(d,'0');assert sha(p)==start
                    r.reset();loadweights(r,p);state=load_file(str(p),device='cpu')
                    for k,b in r.net.named_parameters():
                        if b.requires_grad:assert b.grad is None and torch.equal(b.detach().cpu(),state.pop(k))
                    assert not state
                r.net.eval()
                test=verify(r,[table[k]for k in steps[0]])
                record=t.learn(r,table,steps,a)
                r.net.eval()
                adapters[v]=save(r,weight(d,v))
                trace[v]=dict(initial=start,test=test,record=record)
            entry=trace[v];assert entry['initial']==start and entry['test']<.025
            t.check(a,table,steps,entry['record'])
            assert all(sum(item[f]for item in entry['record'])==budget[g]for f,g in [('inp','inputs'),('out','outputs'),('padded','padded')])
            bills[v]=dict(parent=start,adapter=adapters[v],**budget)
            print(mode,m,form,v,budget['steps'],budget['inputs'],round(time.monotonic()-tic,1),flush=True)
    assert len(set(adapters.values()))==len(bills)==len(trace)==5
    assert sig==pins(m)
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),config=vars(a),
              proof=put(d/'practice.json',trace),bills=bills,adapters=adapters,elapsed=time.monotonic()-tic)))
    else:
        tr.check();assert z['bills']==bills
        print('verified',put(dest(m,form)/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),bills=bills)))
        assert access(m,form)[1]==z
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
