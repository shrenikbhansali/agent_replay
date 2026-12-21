"""Chronological and single-release interventions on two sources of help for SGD."""
import sqlite3,sys,time,os
import join866 as design
import service764 as earlier
from join866 import ROOT,Path,load,sha,hx,put,t,panel,gen,config
OUT=ROOT/'results/program/867'
def dest(a):return OUT/a.m/a.order/a.policy
def folder(a,j):return ROOT/'runs'/('_'.join(['pair867',a.m,a.order,a.policy,j]))
def weight(d,i):return d/(str(i)+'.safetensors')
def pins(a):
    sig=design.pins(a.m,a.order)
    f=design.loc(a.m,a.order)
    assert load(f)['pins']==sig
    for p in (f,Path(__file__),Path(earlier.__file__),Path(earlier.common.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def times(a):return range(int(a.policy!='B'),8)
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['config']==vars(a)and z['pins']==pins(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    info=load(d/'environment.json')
    assert info['seed']==a.seed and info['rank']==8 and info['target']=='full'and info['model']==load(ROOT/'env'/(a.m+'.json'))
    assert z['out']==sha(d/'results.json')and len(z['bills'])==len(z['adapters'])==len(times(a))
    assert all(z['adapters'][str(i)]==sha(weight(d,i))for i in times(a))
    return d,z
def access(a):
    h=dest(a);p=h/'checked.json';r=load(p);d,z=origin(a,r['job'])
    assert r['verifier']!=r['job']and sha(d/'sealed.json')==r['digest']and sha(h/'calls.json')==r['calls']
    return load(h/'calls.json'),z,sha(p)
def run(mode,*args):
    assert mode in ('train','verify')
    j=job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    a=config(*args);sig=pins(a)
    contract=load(design.loc(a.m,a.order))
    parent=None
    if a.policy!='B':
        b=config(a.m,a.order,'B')
        _,base,parent=access(b)
        startdir=folder(b,base['job'])
    if mode=='train':
        import torch
        from schoollm import loadweights,save,verify
        from safetensors.torch import load_file
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        assert 'H100'in torch.cuda.get_device_name(0)
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,sig)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
        assert not getattr(r.net.config,'attention_dropout',0.)
        traces={};adapters={}
    else:
        r=None;d,z=origin(a,j);traces=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        assert parent==z['parent'];adapters=z['adapters']
    rows=[];bills=[]
    for i in times(a):
        key=str(i);initial=None
        external=(a.policy in 'PQ'or(a.policy in 'XY'and i==1))
        if i:initial=(base['adapters']if external else adapters)[str(i-1)]
        table,steps,budget=design.prepare(a,i,design.encode(tr,a.order,i))
        assert budget==contract['history'][a.policy][i]
        if mode=='train':
            if external:
                r.reset();loadweights(r,weight(startdir,i-1))
            if i:
                path=weight(startdir if external else d,i-1)
                assert sha(path)==initial
                expected=load_file(str(path),device='cpu')
                for k,v in r.net.named_parameters():
                    if v.requires_grad:assert v.grad is None and torch.equal(v.detach().cpu(),expected.pop(k))
                assert not expected
            r.net.eval();test=verify(r,[table[k]for k in steps[0]])
            trace=t.learn(r,table,steps,a)
            r.net.eval();adapters[key]=save(r,weight(d,i))
            rec=traces[key]=dict(start=initial,check=test,trace=trace)
        else:rec=traces[key]
        assert rec['start']==initial and rec['check']<.025
        t.check(a,table,steps,rec['trace'])
        for f,g in [('inp','inputs'),('out','outputs'),('padded','padded')]:
            assert sum(x[f]for x in rec['trace'])==budget[g]
        stats={}
        if i:
            messages,links,near=design.questions(a.order,i)
            raw,stats,lines=earlier.score('run'if mode=='train'else'verify',r,tr,a,contract,i,messages,links,near,rec.get('responses'))
            if mode=='train':rec['responses']=raw
            else:
                assert len(lines)==4*len(links)
                rows.append(dict(routes=links,near=near,answers=lines))
        assert set(rec)=={'start','check','trace'}|({'responses'}if i else set())
        bills.append(dict(i=i,start=initial,end=adapters[key],train=budget,read=stats))
        print(mode,a.m,a.order,a.policy,i+1,budget['n'],stats.get('distinct',0),round(time.monotonic()-tic,2),flush=True)
    assert sig==pins(a)and len(adapters)==len(traces)==len(bills)==len(times(a))
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,code=code,config=vars(a),pins=sig,parent=parent,
                env=sha(d/'environment.json'),adapters=adapters,out=put(d/'results.json',traces),
                bills=bills,elapsed=time.monotonic()-tic)),flush=True)
    else:
        tr.check()
        assert z['bills']==bills and len(rows)==7
        q=dest(a);q.mkdir(exist_ok=False,parents=True)
        print('verified',put(q/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),
                            calls=put(q/'calls.json',rows),elapsed=time.monotonic()-tic)),flush=True)
        assert access(a)[0]==rows
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
