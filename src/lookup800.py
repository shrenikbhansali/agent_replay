"""Sealed nearest-example rankings from a chronologically available two-shot archive."""
import sqlite3,os,sys,collections,math,itertools,time,functools
import delay738 as orig
from delay738 import ROOT,Path,load,put,hx,sha,normal
import numpy as np
OUT=ROOT/'results/program/800'
PLAN=ROOT/'notes/800_pre.md'
ENC='e5base'
META=ROOT/'env'/(ENC+'.json')
METHODS='WBEH'
def pins():
    p=orig.pins('olmo7')
    for f in [PLAN,META,Path(__file__),orig.loc('olmo7')]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def sources(i):
    # Load all teaching requests only for their own release. Preserve original archive IDs.
    bank=orig.memory(i)
    fit=orig.old.state(i)[2]+(orig.memory(i-1)if i else [])
    public=sum([orig.old.get('public',j)for j in range(i+1)],[])
    out={x['key']:x['q']for x in fit+public}
    assert len(out)==len(fit)+len(public)==len({normal(q)for q in out.values()})
    assert {x['key']for x in bank}<=set(out) and all(set(x)=={'key','q'}for x in public)
    assert not any(x['key']in {d['key']for d in bank}for x in public)
    return bank,out
def net():
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(min(int(os.getenv('SLURM_CPUS_PER_TASK','2')),4))
    torch.set_num_interop_threads(1)
    info=load(META);d=ROOT/'models'/ENC
    assert info['repo']=='intfloat/e5-base-v2'
    assert all(sha(d/n)==x['sha256'] for n,x in info['files'].items())
    tok=AutoTokenizer.from_pretrained(str(d),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(d),local_files_only=True,trust_remote_code=False,use_safetensors=True,
                                    dtype=torch.float32,attn_implementation='eager').eval()
    assert model.config.model_type=='bert'
    limit=load(d/'sentence_bert_config.json')['max_seq_length']
    @torch.inference_mode()
    def encode(rows,role):
        t0=time.monotonic()
        assert role in ('query','passage')
        index=sorted(rows);txt=[role+': '+rows[k]for k in index]
        lengths=np.array([len(x)for x in tok(txt,truncation=False,padding=False,return_attention_mask=False,verbose=False)['input_ids']])
        out={}
        # Fixed batch partitions by request key. No feature aggregation across examples.
        padding=0
        for j in range(0,len(txt),24):
            inputs=tok(txt[j:j+24],truncation=True,padding=True,max_length=limit,return_tensors='pt')
            mask=inputs['attention_mask']
            assert np.array_equal(mask.sum(1).numpy(),np.minimum(lengths[j:j+24],limit))
            padding+=int(mask.numel())
            h=model(**inputs).last_hidden_state
            h=torch.nn.functional.normalize((h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None],dim=-1)
            for k,x in zip(index[j:j+24],h.numpy(),strict=True):
                assert abs(np.linalg.norm(x)-1)<2e-5 and k not in out
                out[k]=x.copy()
        return out,dict(n=len(out),tokens=int(np.minimum(lengths,limit).sum()),max=int(lengths.max()),
            truncated=int((lengths>limit).sum()),padded=padding,seconds=time.monotonic()-t0)
    return encode
@functools.lru_cache(None)
def terms(q):return collections.Counter(normal(q).split())
def rank(q,ids,words,sim):
    # Leave the current query out of both the candidates and BM25 corpus counts.
    assert len(ids)>=2 and len(ids)==len(set(ids)) and all(normal(words[k])!=normal(q)for k in ids)
    tf=[terms(words[k])for k in ids]
    lengths=[sum(w.values())for w in tf]
    N=len(ids);mean=sum(lengths)/N
    count=collections.Counter(t for v in tf for t in v)
    qw=sorted(terms(q));assert qw and min(lengths)>0
    def bm(w,n):
        return sum(math.log1p((N-count[t]+.5)/(count[t]+.5))*2.2*w[t]/(w[t]+1.2*(.25+.75*n/mean))
                   for t in qw if t in w)
    def order(scores):
        return sorted(ids,key=lambda k:(-scores[k],k))
    score=dict(W={k:len(set(w)&set(qw))/math.sqrt(len(w)*len(qw))for k,w in zip(ids,tf,strict=True)},
               B={k:bm(w,n)for k,w,n in zip(ids,tf,lengths,strict=True)},E={k:float(sim[k])for k in ids})
    ranks={h:{k:j for j,k in enumerate(order(score[h]),1)}for h in 'BE'}
    score['H']={k:sum(1/(60+ranks[h][k])for h in 'BE')for k in ids}
    return {h:order(s)[:2]for h,s in score.items()}
def study():
    sig=pins();model=net();qvec={};docs={};stored={};fees=[];out=[]
    for i in range(4):
        bank,requests=sources(i)
        words={x['key']:x['q']for x in bank}
        fresh={k:q for k,q in words.items()if k not in docs}
        freshq={k:q for k,q in requests.items()if k not in qvec}
        assert len(fresh)==len(orig.old.get('menu',i))*2
        assert len(freshq)==20*len(fresh)
        # Distinct immutable encodings of each text. Queries never become passage vectors.
        qry,read=model(freshq,'query');doc,add=model(fresh,'passage')
        qvec.update(qry);docs.update(doc);stored.update(fresh)
        assert words==stored and set(words)==set(docs)
        index=sorted(words);matrix=np.stack([docs[k]for k in index])
        fees.append(dict(round=i+1,query=read,passage=add,archive=len(bank),bytes=int(matrix.nbytes)))
        print('stage',i+1,fees[-1],flush=True)
        rows={}
        for k,q in sorted(requests.items()):
            keep=[j for j in index if j!=k]
            sim=dict(zip(index,matrix@qvec[k],strict=True))
            rows[k]=rank(q,keep,words,sim)
            assert rows[k]['W']==[x['key']for x in orig.rank(i,q)]
        out.append(rows)
    assert len(qvec)==2000 and len(docs)==100 and sig==pins()
    OUT.mkdir(parents=True,exist_ok=False)
    print(put(OUT/'sealed.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,fees=fees,
             digest=put(OUT/'rank.json',out))))
def read():
    p=OUT/'sealed.json';s=load(p)
    assert pins()==s['pins'] and s['digest']==sha(OUT/'rank.json')
    rows=load(OUT/'rank.json')
    for i in range(4):
        bank,req=sources(i);keys={r['key']for r in bank}
        assert set(rows[i])==set(req)
        for k,v in rows[i].items():
            assert set(v)==set(METHODS)
            assert all(set(x)<=keys-{k} and len(set(x))==len(x)==2 for x in v.values())
            assert v['W']==[x['key']for x in orig.rank(i,req[k])]
    return rows,sha(p)
if __name__=='__main__':
    os.umask(0o077)
    study();print(read()[1])
