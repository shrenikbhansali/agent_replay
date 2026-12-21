"""One intervention from each pre-update mixed adapter. No rollouts until all decisions are sealed."""
import sqlite3,os,sys,collections,time
import house783 as design
from house783 import ref,prev,fit,ROOT,Path,hx,sha,put,load,config,lib,choose,t,panel,gen,CAP,loss
OUT=ROOT/'results/program/784'
def dest(a):return OUT/a.m/a.order/a.copy
def folder(a,j):return ROOT/'runs'/('_'.join(['copy784',a.m,a.order,a.copy,j]))
def weight(d,i):return d/(str(i)+'.safetensors')
def pins(a):
    sig=design.pins(a)
    doc=design.path(a.m,a.order);z=load(doc)
    assert z['pins']==sig and z['order']==a.order and z['model']==a.m
    for f in map(Path,[__file__,doc,design.__file__,choose.grammar.__file__]):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['config']==vars(a)and z['pins']==pins(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['rank']==8 and env['target']=='full'and env['model']==load(ROOT/'env'/(a.m+'.json'))
    assert z['out']==sha(d/'results.json')and len(z['bills'])==len(z['adapters'])==5
    assert all(sha(weight(d,i+1))==w for i,w in enumerate(z['adapters']))
    return d,z
def access(a):
    h=dest(a);p=h/'checked.json';r=load(p);d,z=origin(a,r['job'])
    assert sha(d/'sealed.json')==r['digest']and sha(h/'calls.json')==r['calls']
    return load(h/'calls.json'),z,sha(p)
def run(mode,*args):
    assert mode in ('train','verify')
    j=job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    a=config(*args);sig=pins(a)
    contract=load(design.path(a.m,a.order));serving=load(ref.path(a))
    models,history=prev.source(a)
    assert history==contract['history']and len(models)==6
    if mode=='train':
        import torch
        from schoollm import loadweights,save,verify
        from safetensors.torch import load_file
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,sig)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        traces=[];adapters=[]
    else:
        d,z=origin(a,j);traces=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        assert history==z['history'];adapters=z['adapters']
    lines={};bills=[]
    for i in range(1,6):
        h='VX'+str(i-1);target=history['charges']['VX'+str(i)]['weights']
        start=models[h];initial=history['charges'][h]['weights'];assert sha(start)==initial
        table,steps,budget,info=design.prepare(tr,a,i)
        assert budget==contract['budgets'][a.copy][i-1]
        if mode=='train':
            r.reset();loadweights(r,start);r.net.eval()
            expected=load_file(str(start),device='cpu')
            for k,v in r.net.named_parameters():
                if v.requires_grad:
                    assert v.grad is None and torch.equal(v.detach().cpu(),expected.pop(k))
            assert not expected
            test=verify(r,[table[k]for k in steps[0]])
            trace=loss.learn(r,table,steps,a,info)
            r.net.eval()
            adapters.append(save(r,weight(d,i)))
        else:
            line=traces[i-1];test=line['test'];trace=line['trace']
            assert line['start']==initial and line['budget']==budget
        loss.check(a,table,steps,trace,info,budget)
        assert test<.025 and len(trace)==32 and sum(z0['n']for z0 in trace)==256
        for f,g in [('inp','inputs'),('out','outputs'),('padded','padded')]:assert sum(x[f]for x in trace)==budget[g]
        messages,routes,bank,mem,near,index=ref.material(a.order,i)
        assert index==serving['ledger'][i-1]
        engine=choose.Decoder(bank)
        if mode=='train':
            outputs=engine.greedy(r,messages,cap=CAP,budget=22528)
            traces.append(dict(start=initial,budget=budget,test=test,trace=trace,outputs=outputs))
        else:
            outputs=line['outputs'];answers=lines[str(i)]={}
            for k,msg in messages.items():
                x=outputs[k];engine.check(tr,msg,x,CAP)
                text=gen.decoded(tr,x)
                assert lib.emit(lib.decode(text,bank))==text
                answers[k]=dict(text=text,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
        assert set(messages)==set(outputs)
        tokens={u:x['tokens']for u,x in outputs.items()}
        assert hx(tokens)==serving['tokens'][i-1]['digest']
        stats=dict(reads=hx(tokens),inputs=sum(tokens.values()),outputs=sum(len(q['seq'])for q in outputs.values()),
                   padded=sum(q['padded']for q in outputs.values()),queries=len(messages),index=index)
        bills.append(dict(start=initial,after=adapters[i-1],original=target,train=budget,serve=stats,same=target==adapters[i-1]))
        print(mode,a.m,a.order,a.copy,i+1,len(messages),stats['outputs'],bills[-1]['same'],round(time.monotonic()-tic,2),flush=True)
    assert len(bills)==len(traces)==5 and sig==pins(a)
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,config=vars(a),pins=sig,code=code,env=sha(d/'environment.json'),
               history=history,out=put(d/'results.json',traces),adapters=adapters,bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check();assert z['bills']==bills
        h=dest(a);h.mkdir(parents=True,exist_ok=False)
        print('verified',put(h/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(h/'calls.json',lines))))
        assert access(a)[0]==lines
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
