"""Direct atomic commands in the same household games. Optional exact menu constraint."""
import sqlite3,os,sys,time,collections,functools
import fit608 as train
import generate526 as gen
from fit608 import ROOT,Path,hx,sha,put,load,panel,t,NS,lang,lib,pre
OUT=ROOT/'results/program/609'
def options(m,v,j,i,language,decoder):
    assert i in ('0','6')and j.isdigit()and decoder in ('open','menu')and language in 'T012'
    a=train.config(m,v)
    a.release=int(i);a.source=j;a.language=language;a.decoder=decoder
    return a
def pin(a):
    v=train.pins(a)
    for p in (Path(__file__),Path(gen.__file__),Path(panel.validation.__file__),Path(pre.data.wording.__file__)):
        v['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return v
def folder(a,job):
    return ROOT/'runs'/('_'.join(['direct609',a.m,a.v,a.source,str(a.release),a.language,a.decoder,job]))
def dest(a):return OUT/a.m/a.v/a.source/str(a.release)/a.language/a.decoder
class Mask:
    def __init__(self,tables,width,eos,pad):
        self.tables=tables;self.width=width;self.eos=eos;self.pad=pad
    def __call__(self,input_ids,scores):
        import torch
        tails=input_ids[:,self.width:].tolist()
        opts=[tbl[tuple(seq)]if self.eos not in seq else (self.pad,)for seq,tbl in zip(tails,self.tables)]
        n=max(map(len,opts))
        ix=torch.tensor([list(z)+[z[-1]]*(n-len(z))for z in opts],device=scores.device,dtype=torch.long)
        return torch.full_like(scores,-torch.inf).scatter_(1,ix,scores.gather(1,ix))
def constrained(r):
    import torch
    from transformers import LogitsProcessorList
    tr=r.tok;eos=tr.eos_token_id;pad=tr.pad_token_id
    r.net.eval();net=r.net.get_base_model()
    @functools.lru_cache(maxsize=16384)
    def literal(cmd):
        seq=tuple(tr.encode(cmd,add_special_tokens=False))
        assert gen.decoded(tr,dict(seq=list(seq)))==cmd and eos not in seq
        assert lang.core.literal('home',{},cmd)==cmd and 0<len(seq)<24
        return seq+(eos,)
    @functools.lru_cache(maxsize=3072)
    def choices(menu):
        v=collections.defaultdict(set)
        for cmd in menu:
            seq=literal(cmd)
            for j,c in enumerate(seq):v[seq[:j]].add(c)
        return {k:tuple(sorted(values))for k,values in v.items()}
    def fn(req,j):
        cap=24;encoded={};menus={}
        for k,(text,limit) in req.items():
            assert limit==cap
            before,tag,after=text.rpartition('\nAvailable commands: ')
            assert tag and before
            menu=tuple(after.split('\nGive only the single next game command')[0].split(' | '))
            assert menu and all(menu)
            menus[k]=menu;encoded[k]=gen.prepare(tr,text)
        out={}
        with torch.inference_mode():
            for pack in gen.groups(encoded,cap,22528):
                width=len(encoded[pack[-1]])
                assert width+cap<=net.config.max_position_embeddings
                x=[[pad]*(width-len(encoded[k]))+encoded[k]for k in pack]
                att=[[0]*(width-len(encoded[k]))+[1]*len(encoded[k])for k in pack]
                mask=Mask([choices(menus[k])for k in pack],width,eos,pad)
                y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(att,device='cuda'),
                   use_cache=True,do_sample=False,num_beams=1,max_new_tokens=cap,eos_token_id=eos,pad_token_id=pad,
                   logits_processor=LogitsProcessorList([mask]),return_dict_in_generate=False)
                for k,g in zip(pack,y[:,width:].cpu().tolist()):
                    seq=g[:g.index(eos)+1]
                    assert 0<len(seq)<=cap
                    row=dict(seq=seq,tokens=len(encoded[k]),padded=width,decwidth=len(g),digest=hx(encoded[k]))
                    cmd=gen.decoded(tr,row);assert cmd in menus[k];out[k]=(row,cmd)
        assert set(out)==set(req)
        return out
    return fn
def origin(a,job):
    d=folder(a,job);doc=load(d/'sealed.json')
    assert doc['job']==job and load(d/'args.json')==vars(a) and doc['pins']==pin(a)
    assert sha(d/'source.tar.gz')==doc['archive']and sha(d/'environment.json')==doc['env']and sha(d/'paths.json')==doc['paths']
    x=load(d/'environment.json')
    assert x['model']==load(ROOT/'env'/(a.m+'.json')) and x['seed']==a.seed and x['rank']==a.rank and x['target']=='full'
    return d,doc
def measurements(rows):
    return [dict(case=x['case'],mission=x['mission'],first=x['first'],steps=len(x['path']),win=x['win'],
                  at15=int(x['win']and len(x['path'])<=15),invalid=sum(1-y['legal']for y in x['path']),
                  inputs=sum(y['reader']['tokens']for y in x['path']),outputs=sum(len(y['reader']['seq'])for y in x['path']),
                  stalls=sum(y['same']for y in x['path']))for x in rows]
def certified(a):
    p=dest(a)/'checked.json';z=load(p)
    d,doc=origin(a,z['job'])
    assert doc['weights']==train.approved(train.config(a.m,a.v),a.source)[1][a.release]['weights']
    assert z['seal']==sha(d/'sealed.json') and z['metrics']==sha(dest(a)/'metrics.json')
    return load(dest(a)/'metrics.json'),sha(p)
def run(mode,*args):
    assert mode in ('play','grade')
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='grade':original,*args=args
    else:original=job
    a=options(*args);sig=pin(a)
    d=folder(a,original);f,stats,record=train.approved(train.config(a.m,a.v),a.source)
    model=train.path(f,a.release);assert stats[a.release]['weights']==sha(model)
    keys=lang.src.frame.requests('home','probe');assert len(keys)==120
    if mode=='play':
        import torch
        from schoollm import loadweights
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);loadweights(r,model);r.net.eval()
        tr=r.tok;call=constrained(r)if a.decoder=='menu'else lang.core.modelcall(r)
    else:
        d,doc=origin(a,original);saved=load(d/'paths.json')
        assert doc['source']==record and doc['weights']==sha(model)
        tr=panel.FixedSize(t.tokenizer(a.m))
    rows=[]
    with lang.live_language(a.language)('home',keys)as env:
        for lo,block in lang.core.slices(keys,'home'):
            if mode=='grade':call=panel.validation.recorded(tr,saved[lo:lo+len(block)])
            result=lang.core.batch(env,block,'P',[],None,tr,call)
            for x in result:
                assert 1<=len(x['path'])<=50 and x['win']==int(x['end'])
                for y in x['path']:
                    assert y['reader'] and not y['examples']and y['rule']is None
                    if a.decoder=='menu':
                        assert y['legal']and y['cmd']==gen.decoded(tr,y['reader'])and y['reader']['seq'][-1]==tr.eos_token_id
            rows.extend(result)
            print(mode,a.v,len(rows),round(time.monotonic()-start,1),flush=True)
    assert list(map(hx,keys))==[x['case']for x in rows]and sig==pin(a)
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=job,pins=sig,archive=archive,env=sha(d/'environment.json'),
              source=record,weights=sha(model),paths=put(d/'paths.json',rows),seconds=time.monotonic()-start)))
    else:
        tr.check();assert rows==saved
        loc=dest(a);loc.mkdir(parents=True,exist_ok=False)
        print('verified',put(loc/'checked.json',dict(job=original,validator=job,seal=sha(d/'sealed.json'),
              metrics=put(loc/'metrics.json',measurements(rows)),seconds=time.monotonic()-start)))
        assert certified(a)[0]==measurements(rows)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
