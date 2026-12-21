"""Tokenization worker. No test keys. Keep first & last 192 review tokens on long inputs."""
from cohort import *
import sent
from transformers import AutoTokenizer
import gzip,sys


def encode(size):
    key="olmo"
    protocol()
    path=DEST/'text.jsonl.gz'
    info=load(DEST/'input.json')
    assert digest(path)==info['text'] and info['plan']==digest(PLAN)
    models=list(names(size))
    paths=[ROOT/'models'/k for k in models]
    files=['tokenizer.json','tokenizer_config.json','special_tokens_map.json']
    files+=['tokenizer.model','added_tokens.json'] if key=='mistral' else ['vocab.json','merges.txt']
    hashes={}
    for name in files:
        vals=[digest(p/name) for p in paths]
        assert len(set(vals))==1
        hashes[name]=vals[0]
    tok=AutoTokenizer.from_pretrained(str(paths[0]),local_files_only=True,trust_remote_code=False)
    assert tok.is_fast
    def wrap(s):return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True)
    marker='__sample_5913937__'
    a,b=wrap(marker).split(marker)
    if not b.endswith('\n'):b+='\n'
    assert b.endswith('<|assistant|>\n')
    encode=lambda x:tok.encode(x,add_special_tokens=False)
    start=a+FIRST
    end=LAST+b+PREFILL
    dummy=start+'a sentence'+end
    letters=[]
    for t in [' A',' B']:
        assert encode(dummy+t)[:-1]==encode(dummy)
        letters.append(encode(dummy+t)[-1])
    assert len(set(letters))==2
    with gzip.open(path,'rt') as f:rec=[json.loads(line) for line in f]
    n=len(rec)
    assert n==N*PANELS
    lengths=np.zeros(n,np.int32)
    raw=np.zeros_like(lengths)
    x=np.zeros((n,512),np.int32)
    for j in range(0,n,1024):
        current=[start+t+end for _,t in rec[j:j+1024]]
        r=tok(current,add_special_tokens=False,return_attention_mask=False,return_offsets_mapping=True,verbose=False)
        for k,(ids,offsets) in enumerate(zip(r['input_ids'],r['offset_mapping']),start=j):
            text=rec[k][1]
            reply=start+text+end
            if not k%521:
                assert wrap(FIRST+text+LAST).rstrip()==(a+FIRST+text+LAST+b).rstrip()
                for l,t in enumerate([' A',' B']):assert ids+[letters[l]]==encode(reply+t)
            begin=next(i for i,(l,u) in enumerate(offsets) if u>len(start))
            stop=len(offsets)-next(i for i,(l,u) in enumerate(reversed(offsets)) if l<len(start)+len(text))
            assert begin<stop<len(ids) and begin>0
            raw[k]=stop-begin
            if raw[k]>384:ids=ids[:begin+192]+ids[stop-192:]
            assert len(ids)<512
            lengths[k]=len(ids)
            x[k,:len(ids)]=ids
        if j%20480==0:print(j,'of',n,max(lengths))
    special=(np.isin(x,tok.all_special_ids)&(np.arange(512)[None,:]<lengths[:,None])).sum(1)
    assert min(lengths)>10
    file=tokenpath(size)
    with file.open('xb') as f:
        np.savez(f,tokens=x[:,:lengths.max()],lens=lengths,content=raw,letters=np.array(letters,dtype=np.int64),
                 uid=np.array([u for u,_ in rec]),special=special)
    prior=sent.DEST/'olmo.npz'
    assert digest(prior)==load(sent.DEST/'olmo.json')['file']
    with np.load(prior) as prev:
        def keyrow(row,ln):return hashlib.sha256(row[:ln].astype('<i4',copy=False).tobytes()).digest()
        z=sent.section(1)
        seen={keyrow(row,ln) for row,ln in zip(prev['tokens'][z],prev['lens'][z])}
    row_hashes=[keyrow(row,ln) for row,ln in zip(x,lengths)]
    stats={'all':dict(n=n,duplicates=n-len(set(row_hashes)),overlap_64=sum(k in seen for k in row_hashes))}
    for i in range(PANELS):
        z=base(i)
        stats[str(i)]=dict(n=int(len(lengths[z])),truncated=int(sum(raw[z]>384)),tokens=int(lengths[z].sum()),
                      max_length=int(max(lengths[z])),min_special=int(min(special[z])),max_special=int(max(special[z])))
    info=dict(key=key,names=models,size=size,letters=letters,wrapper=[a,b],files=hashes,file=digest(file),
              input=digest(DEST/'input.json'),plan=digest(PLAN),code=digest(__file__),stats=stats)
    print(info)
    print(stamp(metadata(size),info))


if __name__=='__main__':encode(int(sys.argv[1]))
