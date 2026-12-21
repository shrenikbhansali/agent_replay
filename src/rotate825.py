"""Shared uniform trajectory and one-release interventions, under two serializations."""
import sqlite3,sys,os,time
import format823 as design
from format823 import ROOT,Path,sha,hx,put,load,t,panel,gen,config,loss,FORMS,ARMS,CAP
OUT=ROOT/'results/program/825'
def dest(a):return OUT/a.m/a.order/a.copy
def folder(a,j):return ROOT/'runs'/('_'.join(['rotate825',a.m,a.order,a.copy,j]))
def weight(d,i):return d/(str(i)+'.safetensors')
def pins(a):
    sig=design.pins(a)
    doc=design.loc(a.m,a.order)
    assert load(doc)['pins']==sig
    for p in (doc,Path(__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def times(a):return range(int(a.copy!='B'),6)
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['config']==vars(a)and z['pins']==pins(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['rank']==8 and env['target']=='full'and env['model']==load(ROOT/'env'/(a.m+'.json'))
    assert z['out']==sha(d/'results.json')and len(z['bills'])==len(z['adapters'])==len(times(a))
    assert all(sha(weight(d,i))==z['adapters'][str(i)]for i in times(a))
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
    proof=load(design.loc(a.m,a.order))
    parent=None
    if a.copy!='B':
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
        assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
        assert not getattr(r.net.config,'attention_dropout',0.)
        traces={};adapters={}
    else:
        d,z=origin(a,j);traces=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
        assert parent==z['parent'];adapters=z['adapters']
    lines={};bills=[]
    for i in times(a):
        key=str(i);initial=None
        if i:initial=(adapters if a.copy=='B'else base['adapters'])[str(i-1)]
        enc=design.encode(tr,a.order,i)
        table,steps,roles=enc;budget,info=design.allocate(a,i,enc)
        assert budget==proof['training'][i][a.copy]
        if mode=='train':
            if a.copy!='B':
                r.reset();loadweights(r,weight(startdir,i-1))
            if i:
                path=weight(d if a.copy=='B'else startdir,i-1)
                assert sha(path)==initial
                expected=load_file(str(path),device='cpu')
                for k,v in r.net.named_parameters():
                    if v.requires_grad:
                        assert v.grad is None and torch.equal(v.detach().cpu(),expected.pop(k))
                assert not expected
            r.net.eval()
            test=verify(r,[table[k]for k in steps[0][:8]])
            trace=loss.learn(r,table,steps,a,info)
            r.net.eval()
            adapters[key]=save(r,weight(d,i))
            line=traces[key]=dict(start=initial,budget=budget,test=test,trace=trace,outputs={})
        else:
            line=traces[key];test=line['test'];trace=line['trace']
            assert line['start']==initial and line['budget']==budget
        loss.check(a,table,steps,trace,info,budget)
        assert test<.025 and len(trace)==(32 if i else 16) and all(z0['n']==16 for z0 in trace)
        for f,g in [('inp','inputs'),('out','outputs'),('padded','padded')]:assert sum(x[f]for x in trace)==budget[g]
        stats={}
        if i:lines[key]={}
        for v in FORMS if i else '':
            messages,routes,bank,index=design.episodes(a.order,i,v)
            engine=design.Decoder(bank,v)
            if mode=='train':
                outputs=engine.greedy(r,messages,cap=CAP,budget=22528)
                line['outputs'][v]=outputs
            else:
                outputs=line['outputs'][v];answers=lines[key][v]={}
                for k,msg in messages.items():
                    x=outputs[k];engine.check(tr,msg,x,CAP)
                    call=design.interpret(gen.decoded(tr,x),bank,v)
                    answers[k]=dict(text=call,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            assert set(messages)==set(outputs)
            tokens={u:x['tokens']for u,x in outputs.items()}
            assert design.serving(messages,routes,index,tokens)==proof['serving'][key][v]
            stats[v]=dict(reads=hx(tokens),inputs=sum(tokens.values()),outputs=sum(len(q['seq'])for q in outputs.values()),
                   padded=sum(q['padded']for q in outputs.values()),queries=len(messages),index=index)
        assert sorted(line['outputs'])==(list(FORMS)if i else[])
        bills.append(dict(start=initial,after=adapters[key],train=budget,serve=stats))
        print(mode,a.m,a.order,a.copy,i+1,[v['queries']for v in stats.values()],round(time.monotonic()-tic,2),flush=True)
    assert len(bills)==len(traces)==len(times(a)) and sig==pins(a)
    if a.copy!='B':assert sha(dest(b)/'checked.json')==parent
    if mode=='train':
        print('sealed',put(d/'sealed.json',dict(job=j,config=vars(a),pins=sig,code=code,env=sha(d/'environment.json'),
               parent=parent,out=put(d/'results.json',traces),adapters=adapters,bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check();assert z['bills']==bills
        h=dest(a);h.mkdir(parents=True,exist_ok=False)
        print('verified',put(h/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(h/'calls.json',lines))))
        assert access(a)[0]==lines
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
