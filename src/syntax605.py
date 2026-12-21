"""Finite language of canonical household calls. No semantic restriction on arguments."""
import sqlite3,sys,os,collections,time,functools
import itertools
import ask599 as ask
import generate526 as gen
import execute602 as sim
import score603 as score
from ask599 import ROOT,Path,hx,sha,put,load,lib,data,lang,panel,t
OUT=ROOT/'results/program/605'
DOC=ROOT/'notes/605_pre.md'
CAP=ask.CAP
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in
            (Path(__file__),Path(gen.__file__),Path(ask.__file__),Path(sim.__file__),Path(score.__file__),DOC,lib.LOCK)}
def visible(bank):
    vocab=sorted(lib.vocabulary())
    assert len(bank)==6 and len(vocab)==108
    for p,o,d in itertools.product(sorted(bank),vocab,vocab):
        yield p+' | '+o+' | '+d
def build(tr,check=False):
    bank=lib.verified();eos=tr.eos_token_id
    prefixes=collections.defaultdict(set)
    codebook=set();fee=collections.Counter();nmax=0;total=0
    it=visible(bank)
    while (rows:=list(itertools.islice(it,2048))):
        encoded=tr(rows,add_special_tokens=False).input_ids
        assert len(encoded)==len(rows)
        if check:
            assert tr.batch_decode(encoded,skip_special_tokens=False,clean_up_tokenization_spaces=False)==rows
            assert all(lib.emit(lib.decode(row,bank))==row for row in rows)
        for raw in encoded:
            assert eos not in raw and 1<len(raw)<CAP
            seq=tuple(raw)+(eos,)
            for j,next_ in enumerate(seq):prefixes[seq[:j]].add(next_)
            assert seq not in codebook
            codebook.add(seq);fee[str(len(seq))]+=1;nmax=max(nmax,len(seq));total+=1
    assert total==69984
    lookup={prefix:tuple(sorted(opts))for prefix,opts in prefixes.items()}
    sig=dict(n=total,nmax=nmax,distribution=dict(fee),size=len(lookup),vocab=hx(tr.get_vocab()),eos=eos,pad=tr.pad_token_id,
             content=hx(sorted(codebook)))
    return lookup,sig
def audit(m):
    sig=pins();tr=panel.FixedSize(t.tokenizer(m));lookup,doc=build(tr,True)
    tr.check();assert sig==pins()
    print('verified',m,doc['n'],doc['nmax'],doc['size'],put(OUT/m/'syntax.json',
          dict(job=os.environ['SLURM_JOB_ID'],pins=sig,signature=doc,model=m)))
class Force:
    def __init__(self,d,width,eos,pad):self.options=d;self.width=width;self.eos=eos;self.pad=pad
    def __call__(self,input_ids,scores):
        import torch
        tail=input_ids[:,self.width:].tolist()
        candidates=[self.options[tuple(row)]if self.eos not in row else (self.pad,)for row in tail]
        n=max(map(len,candidates))
        ix=[list(row)+[row[-1]]*(n-len(row))for row in candidates]
        index=torch.tensor(ix,dtype=torch.long,device=scores.device)
        # Keep original logits exactly on the permitted positions.
        return torch.full_like(scores,-torch.inf).scatter_(1,index,scores.gather(1,index))
class Decoder:
    __file__=gen.__file__
    decoded=staticmethod(gen.decoded)
    def __init__(self,m):
        self.grammar=None;self.m=m
    def init(self,tr):
        if self.grammar is None:
            receipt=load(OUT/self.m/'syntax.json')
            assert receipt['model']==self.m and receipt['pins']==pins()
            self.grammar,doc=build(tr)
            assert doc==receipt['signature']
    def check(self,tr,msg,x,limit):
        self.init(tr)
        plain=gen.check(tr,msg,x,limit)
        seq=x['seq'];assert seq[-1]==tr.eos_token_id
        assert all(i in self.grammar[tuple(seq[:j])]for j,i in enumerate(seq))
        return plain
    def greedy(self,r,texts,cap=24,budget=24576):
        import torch
        from transformers import LogitsProcessorList
        tr=r.tok;self.init(tr)
        eos=tr.eos_token_id;pad=tr.pad_token_id
        r.net.eval();net=r.net.get_base_model()
        encoded={k:gen.prepare(tr,q)for k,q in texts.items()};out={}
        with torch.inference_mode():
            for pack in gen.groups(encoded,cap,budget):
                width=len(encoded[pack[-1]])
                assert width+cap<=net.config.max_position_embeddings
                x=[[pad]*(width-len(encoded[k]))+encoded[k]for k in pack]
                att=[[0]*(width-len(encoded[k]))+[1]*len(encoded[k])for k in pack]
                constraint=LogitsProcessorList([Force(self.grammar,width,eos,pad)])
                y=net.generate(input_ids=torch.tensor(x,device='cuda'),attention_mask=torch.tensor(att,device='cuda'),
                   use_cache=True,do_sample=False,num_beams=1,max_new_tokens=cap,eos_token_id=eos,pad_token_id=pad,
                   logits_processor=constraint,return_dict_in_generate=False)
                for k,g in zip(pack,y[:,width:].cpu().tolist()):
                    seq=g[:g.index(eos)+1]
                    assert 0<len(seq)<=cap and seq[-1]==eos
                    out[k]=dict(seq=seq,tokens=len(encoded[k]),padded=width,decwidth=len(g),digest=hx(encoded[k]))
        assert set(out)==set(texts)
        return out
def configure(m):
    # This script runs in a separate process. Route the standard checks into a separate namespace.
    assert ask.OUT.name=='599'and sim.OUT.name=='602'and score.OUT.name=='603'
    original=ask.pins
    def signed(model):
        assert m==model
        result=original(model);result['files'].update(pins())
        path=OUT/m/'syntax.json';result['syntax']=sha(path)
        return result
    ask.gen=Decoder(m)
    ask.pins=signed
    ask.OUT=OUT/'predict'
    ask.folder=lambda a,job:ROOT/'runs'/('syntax605_'+a.m+'_'+a.fit+'_'+a.language+'_'+job)
    sim.OUT=OUT/'execute'
    score.OUT=OUT/'measure'
def run(mode,*args):
    if mode=='audit':
        for m in args:audit(m)
        return
    configure(args[1]if mode in ('verify','grade')else args[0])
    if mode in ('ask','verify'):ask.run(mode,*args)
    elif mode in ('play','grade'):sim.main('verify'if mode=='grade'else mode,*args)
    elif mode in ('parse','native'):score.run(mode,*args)
    else:raise ValueError(mode)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
