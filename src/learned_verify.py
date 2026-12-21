"""Independent tokenizer and source checks before authorizing any paid requests."""
from collections import Counter
import gzip
from learned import *
from transformers import AutoTokenizer


def verify():
    design()
    spec=load(PREP)
    assert digest(SRC)==spec['source']==SIG
    sel=restore(BASE/'selection.npz',spec['selection'])
    idx=sel['id']
    keys=sel['key']
    docs=sel['document']
    assert len(idx)==N and len(np.unique(idx))==N//2 and (idx[::2]==idx[1::2]).all()
    assert np.array_equal(keys,np.arange(N)%2)
    assert max(Counter(docs).values())<=12 and len(np.unique(docs))==spec['documents']
    prior_doc=restore(news.BASE/'selection.npz',load(news.PREP)['selection'])
    assert not set(prior_doc['id']).intersection(idx)
    assert len(set(prior_doc['document']).intersection(docs))==spec['overlap']
    assert np.isin(docs,prior_doc['document']).sum()==spec['shared']
    selected=set(idx)
    parts={}
    article=0
    with gzip.open(SRC,'rt',encoding='utf8')as handle:
        for j,line in enumerate(handle):
            if not line.strip():article+=1
            if j in selected:
                a,b=line.split('\t')
                parts[j]=(article,a.split(),b.split())
    assert len(parts)==len(selected)
    prompts=[[]for _ in range(2)]
    for row,k,doc in zip(idx,keys,docs):
        r=parts[row]
        assert r[0]==doc and r[1]!=r[2]
        x=r[k+1]
        ok=[i for i,t in enumerate(x,1)if any(map(str.isalpha,t))]
        assert 14<=len(ok)<=24
        for b,sz in enumerate([ok[2],len(x)]):
            prompts[b].append(PREFIX+' '.join(x[:sz])+SUFFIX)
    assert len({x for one in prompts for x in one})==2*N
    counts={}
    for sid in [0,2,4]:
        model=MODELS[sid//2]
        tok=AutoTokenizer.from_pretrained(ROOT/'models'/model,local_files_only=True,trust_remote_code=False)
        seen=set()
        for part in ['train',0,1,2,3]:
            d=euro.data(sid,part)
            seen.update(a[:l].tobytes()for a,l in zip(d['x'],d['length']))
        for part in range(4):
            u=news.data(sid,part)
            seen.update(a[:l].tobytes()for a,l in zip(u['x'],u['length']))
        prior=len(seen)
        for b,block in enumerate(prompts):
            u=data(sid,b)
            assert np.array_equal(u['id'],idx)and np.array_equal(u['key'],keys)
            assert np.array_equal(u['document'],docs)and np.array_equal(u['letters'],d['letters'])
            assert np.array_equal(u['length'],u['raw_length'])and u['length'].max()<=WIDTH
            for off in range(0,N,4096):
                codes1=tok(block[off:off+4096],add_special_tokens=False,padding=False).input_ids
                for i,q in enumerate(codes1,off):
                    z=np.array(q,dtype=np.int32)
                    assert len(z)==u['length'][i] and (u['x'][i,:len(z)]==z).all()
                    assert (u['x'][i,len(z):]==u['pad']).all()
                    seen.add(z.tobytes())
            assert len(seen)==prior+(b+1)*N
            print('unique',model,b,len(seen)-prior)
        counts[model]=len(seen)-prior
    print('complete',stamp(BASE/'verified.json',dict(code=digest(Path(__file__)),prep=digest(PREP),counts=counts)))

if __name__=='__main__':verify()
