"""Apply two neighboring verified weight states to the very same new library."""
import sqlite3,sys,os,time
import exhibit751 as design
from exhibit751 import prev,ROOT,Path,hx,sha,put,load,t,panel,lib,choose,gen,CAP,config
OUT=ROOT/'results/program/752'
STATES=('before','after')
def slot(i,w):return str(i)+'_'+w
def dest(a):return OUT/a.m/a.order/a.label
def folder(a,j):return ROOT/'runs'/('_'.join(['answer752',a.m,a.order,a.label,j]))
def pins(a):
    sig=design.pins(a)
    p=design.path(a)
    pre=load(p);assert pre['pins']==sig and pre['model']==a.m and pre['order']==a.order
    for x in (Path(__file__),Path(design.__file__),p):
        sig['files'][str(x.resolve().relative_to(ROOT))]=sha(x)
    return sig
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['config']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['out']==sha(d/'results.json')and len(z['bills'])==10
    return d,z
def access(a):
    d=dest(a);p=d/'checked.json';r=load(p)
    logs,z=origin(a,r['job'])
    assert r['digest']==sha(logs/'sealed.json')and sha(d/'calls.json')==r['calls']
    return load(d/'calls.json'),z,sha(p)
def run(mode,*args):
    assert mode in ('ask','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a);proof=load(design.path(a))
    models,refs=prev.source(a)
    assert len(models)==6 and all(refs['charges'][a.label+str(i)]['budget']==c for i,c in enumerate(proof['bills'][a.label]))
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        raw={}
    else:
        d,z=origin(a,j);raw=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        assert z['models']==refs
    bills={};lines={};loaded=None
    for i in range(1,6):
        msgs,plan,bank,mem,near,index=design.material(a.order,i)
        assert index==proof['ledger'][i-1]and set(msgs)=={p for row in plan.values()for p in row.values()}
        engine=choose.Decoder(bank)
        for w in STATES:
            key=slot(i,w);weight=a.label+str(i-int(w=='before'))
            assert refs['charges'][weight]['weights']==sha(models[weight])
            if mode=='ask':
                if loaded!=weight:
                    r.reset();loadweights(r,models[weight]);r.net.eval();loaded=weight
                raw[key]=engine.greedy(r,msgs,cap=CAP,budget=22528)
            else:
                answers=lines[key]={}
                for k,msg in msgs.items():
                    x=raw[key][k];engine.check(tr,msg,x,CAP)
                    cmd=gen.decoded(tr,x)
                    assert lib.emit(lib.decode(cmd,bank))==cmd
                    answers[k]=dict(text=cmd,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            assert set(raw[key])==set(msgs)
            tokens={k:x['tokens']for k,x in raw[key].items()}
            assert hx(tokens)==proof['tokens'][i-1]['digest']
            replies=list(raw[key].values())
            bills[key]=dict(model=weight,records=len(plan),distinct=len(replies),queries=len(msgs),
                       inputs=sum(tokens.values()),outputs=sum(len(x['seq'])for x in replies),
                       padded=sum(x['padded']for x in replies),width=sum(x['decwidth']for x in replies))
            print(mode,a.m,a.order,a.label,i+1,w,len(msgs),sum(tokens.values()),round(time.monotonic()-tic,1),flush=True)
    assert pins(a)==stamp and len(raw)==len(bills)==10
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=stamp,config=vars(a),code=code,env=sha(d/'environment.json'),
               models=refs,out=put(d/'results.json',raw),bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check()
        assert z['bills']==bills and len(lines)==10
        loc=dest(a);loc.mkdir(exist_ok=False,parents=True)
        print('verified',put(loc/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(loc/'calls.json',lines),
            elapsed=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
