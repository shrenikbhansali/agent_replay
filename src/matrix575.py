"""Fill out the supervised replay trajectory using identical held-prompt batches at every release."""
import sqlite3,sys,os,time,collections
import verify533 as prev
from verify533 import ROOT,Path,sha,hx,load,put,base,CODES,ORDERS,MODELS,DRAWS,TASKS,NS,json,FixedSize
DOC=ROOT/'notes/575_pre.md'
OUT=ROOT/'results/program/575'
def config(m,o,draw):
    a=prev.opts(m,o,draw,'CL')
    return NS(**{k:v for k,v in vars(a).items()if k!='v'})
def tag(a):return '_'.join(['matrix575',a.m,a.o,a.draw])
def folder(a):return OUT/a.m/('order'+a.o)/('bank'+a.draw)
def raw(a,job):return ROOT/'runs'/(tag(a)+'_'+job)
def paths():return [Path(__file__),DOC,Path(prev.__file__),ROOT/'src/seal511.py',ROOT/'src/score503.py',*prev.paths()]
def pins():return {p.name:sha(p)for p in paths()}
def proof(a):
    folder=prev.dest(a.m,a.o,a.draw)
    seal=folder/'seal.json';info=load(seal)
    assert info['pins']==prev.auditpins()
    batches={};index={}
    for v in CODES:
        z=info['proof'][v]
        args=prev.opts(a.m,a.o,a.draw,v)
        d=ROOT/'runs'/(prev.name(args)+'_'+z['job'])
        assert z['folder']==d.name and z['receipt']==sha(d/'complete.json')
        assert load(d/'args.json')==vars(args)
        summary=load(d/'complete.json')
        assert summary['job']==z['job']and summary['receipt']==sha(d/'trained.json')
        audit=load(d/'trained.json');assert audit['trace']==sha(d/'trace.json')
        trace=load(d/'trace.json')
        assert [q['task']for q in trace]==ORDERS[a.o]
        assert trace[-1]['task']=='task875'
        for stage in range(1,15):
            weight=trace[stage-1]['weights'];k='-'.join((v,str(stage)))
            index[k]=weight
            if weight not in batches:batches[weight]=d/f'stage{stage}.safetensors'
        assert index[v+'-1']==z['initial']
    assert len({index[v+'-1']for v in CODES})==1
    assert all(sha(path)==key for key,path in batches.items())
    return batches,dict(seal=sha(seal),assignment=index,sources={k:t.parent.name for k,t in batches.items()})
def submit(*args):
    import torch
    from lmcore import make_run,now
    from schoollm import loadweights
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    a=config(*args);job=os.environ['SLURM_JOB_ID'];tic=now()
    weights,stamp=proof(a);sig=pins()
    d=make_run(tag(a),a,paths());r=base.reader(a,d)
    r.net.eval()
    obs=base.board(a,r.tok);net=r.net.get_base_model()
    eos=r.tok.eos_token_id;pad=r.tok.pad_token_id
    assert eos==net.generation_config.eos_token_id
    file=d/'decoded.jsonl';ledger={}
    layout=list(base.groups(obs,a.o,15))
    assert sum(len(seq)for cap,seq in layout)==360
    print('start',len(weights),len(layout),round(now()-tic,1),flush=True)
    with torch.inference_mode(),file.open('x')as f:
        for j,(key,adapter)in enumerate(weights.items()):
            start=now();loadweights(r,adapter)
            n=cuts=calls=0
            for cap,rows in layout:
                width=len(rows[-1][-1])
                x=[[pad]*(width-len(p))+p for _,_,p in rows]
                mask=[[0]*(width-len(p))+[1]*len(p)for _,_,p in rows]
                y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                    use_cache=True,do_sample=False,num_beams=1,max_new_tokens=cap,eos_token_id=eos,pad_token_id=pad,
                    return_dict_in_generate=False)
                for (t,k,p),out in zip(rows,y[:,width:].cpu().tolist()):
                    stop=eos in out;z=out[:out.index(eos)+1]if stop else out
                    assert 1<=len(z)<=cap and (stop or len(z)==cap)
                    cuts+=int(not stop);n+=len(z);calls+=1
                    print(json.dumps([key,t,k,len(p),z],separators=(',',':')),file=f)
                f.flush()
            assert calls==360
            ledger[key]=dict(tokens=n,capped=cuts,calls=calls,elapsed=now()-start)
            print('read',j+1,len(weights),n,cuts,round(now()-tic,1),flush=True)
    assert sig==pins()
    print('done',put(d/'complete.json',dict(job=job,proof=stamp,layout=hx(layout),meter=ledger,
          file=sha(file),peak=torch.cuda.max_memory_allocated()/2**20,seconds=now()-tic)))
def review(job,*args):
    a=config(*args);start=time.monotonic()
    d=raw(a,job);z=load(d/'complete.json')
    assert job==z['job']and vars(a)==load(d/'args.json')
    sig=pins()
    assert sig==load(d/'hashes.json')
    for name,fp in sig.items():assert sha(d/'code'/name)==fp
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{a.m}.json')and env['rank']==8 and env['seed']==a.k and env['target']=='full'
    assert ('H200'if a.m=='olmo7'else'H100')in env['gpu']
    assert z['file']==sha(d/'decoded.jsonl')
    weights,stamp=proof(a);assert stamp==z['proof']and set(weights)==set(z['meter'])
    tr=FixedSize(base.tok(a.m))
    obs=base.board(a,tr)
    layout=list(base.groups(obs,a.o,15))
    assert hx(layout)==z['layout']
    results={}
    with (d/'decoded.jsonl').open()as f:
        for j,w in enumerate(weights):
            rec={};n=miss=0
            for cap,rows in layout:
                for t,k,p in rows:
                    key,b,c,ni,y=json.loads(next(f))
                    assert (w,t,k,len(p))==(key,b,c,ni)and k not in rec
                    assert all(type(v)==int and 0<=v<len(tr)for v in y)
                    assert 1<=len(y)<=cap and tr.eos_token_id not in y[:-1]
                    cut=int(y[-1]!=tr.eos_token_id);assert not cut or len(y)==cap
                    rec[k]=[tr.decode(y,skip_special_tokens=True,clean_up_tokenization_spaces=False),ni,len(y),cut]
                    miss+=cut;n+=len(y)
            assert len(rec)==360 and z['meter'][w]==dict(tokens=n,capped=miss,calls=len(rec),elapsed=z['meter'][w]['elapsed'])
            results[w]=rec
            if j%12==0:print('verified',j+1,round(time.monotonic()-start,2),flush=True)
        assert not f.read().strip()
    tr.check()
    loc=folder(a);loc.mkdir(parents=True,exist_ok=False)
    print('sealed',put(loc/'seal.json',dict(job=job,verify=os.environ['SLURM_JOB_ID'],args=vars(a),pins=sig,
              training=stamp['seal'],receipt=sha(d/'complete.json'),pred=put(loc/'predictions.json',results),
              seconds=time.monotonic()-start)))
def locked(a):
    loc=folder(a);p=load(loc/'seal.json')
    d=raw(a,p['job']);z=load(d/'complete.json')
    assert p['args']==vars(a)and p['pins']==pins()
    assert p['receipt']==sha(d/'complete.json')and p['pred']==sha(loc/'predictions.json')
    old,prior,preds=prev.locked(a.m,a.o,a.draw)
    assert sha(old/'seal.json')==p['training']==z['proof']['seal']
    return loc,p,z,preds,load(loc/'predictions.json')
if __name__=='__main__':
    os.umask(0o077);{'read':submit,'seal':review}[sys.argv[1]](*sys.argv[2:])
