"""One immutable shared input across versions. CPU tokenizer, pinned HF chat wrapper."""
from stats_io import *
from grid_paths import GRID,PREFIX,NAMES
from qa_data import render,LETTERS
from transformers import AutoTokenizer
import gzip
import itertools
import math


def main():
    path=GRID/'questions.jsonl.gz'
    assert digest(path)==(GRID/'prompts.sha256').read_text().strip()
    with gzip.open(path,'rt') as f:rows=[json.loads(s) for s in f]
    pins=['tokenizer.json','tokenizer_config.json','merges.txt','vocab.json','special_tokens_map.json']
    for file in pins:
        hs={load(ROOT/'env'/f'{k}.json')['files'][file]['sha256'] for k in NAMES}
        assert len(hs)==1 and {digest(ROOT/'models'/k/file) for k in NAMES}==hs
    tk=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),local_files_only=True,trust_remote_code=False)
    def wrap(z):return tk.apply_chat_template([dict(role='user',content=z)],tokenize=False,add_generation_prompt=True)
    before,after=wrap('____783XXXX').split('____783XXXX')
    assert after.endswith('<|assistant|>\n')
    ids=lambda s:tk.encode(s,add_special_tokens=False)
    prefix=ids(PREFIX)
    allid=[]
    for pref,space in zip(('',PREFIX),('',' ')):
        letters=[]
        for w in LETTERS[:5]:
            z=space+w
            j,=ids(z)
            assert ids(before+'test.'+after+pref+z)==ids(before+'test.'+after+pref)+[j]
            letters.append(j)
        allid.append(letters)
    n=sum(math.factorial(len(r['options'])) for r in rows)
    print('n',n,'original',len(rows),'tokens',allid,'prefill',prefix)
    perm=np.full((n,5),-1,dtype=np.int8)
    root=np.empty(n,dtype=np.int32)
    lengths=np.empty(n,dtype=np.int32)
    chunk=[]
    total=0
    end=0
    work=GRID/'tokens.i32'
    def submit():
        nonlocal chunk,total,end
        encoded=tk(chunk,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
        for j in [0,len(chunk)//2,len(chunk)-1]:
            assert ids(chunk[j]+PREFIX)==encoded[j]+prefix
        ll=np.array(list(map(len,encoded)))+len(prefix)
        data=np.fromiter((t for v in encoded for x in (v,prefix) for t in x),dtype='<i4',count=int(ll.sum()))
        lengths[end:end+len(encoded)]=ll
        end+=len(encoded)
        total+=len(data)
        data.tofile(f)
        chunk=[]
        if end%40960==0:print(end,total)
    i=0
    with open(work,'wb') as f:
        for m,r in enumerate(rows):
            q,a=r['q'],r['options']
            k=len(a)
            assert 2<=k<=5
            for p in itertools.permutations(range(k)):
                chunk.append(before+render(q,a,p)+after)
                root[i]=m;perm[i,:k]=p;i+=1
                if len(chunk)>=4096:submit()
        if chunk:submit()
    assert i==n==end and total==lengths.sum() and lengths.max()<4096
    np.savez(GRID/'meta.npz',perm=perm,root=root,lengths=lengths,letters=np.array(allid),
             prefix=np.array(prefix),uid=np.array([r['uid'] for r in rows]),flag=np.array([r['flag'] for r in rows]))
    meta=dict(count=n,tokens=total,items=len(rows),files={f:digest(GRID/f) for f in ['meta.npz','tokens.i32']},
              prompt_sha=digest(path),longest=int(lengths.max()),prefix=PREFIX)
    print(meta)
    (GRID/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
