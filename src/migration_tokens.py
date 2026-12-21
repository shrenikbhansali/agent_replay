"""Offline chat formatting using a shared tokenizer and no score file."""
from migration import *
from transformers import AutoTokenizer
import stats_io as io


def build():
    protocol()
    pins=load(BASE/'input.json')
    files=['tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json']
    hashes={}
    for name in files:
        data=[digest(ROOT/'models'/m/name) for m in MODELS]
        assert len(set(data))==1
        hashes[name]=data[0]
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/MODELS[0]),local_files_only=True,trust_remote_code=False)
    assert tok.is_fast and tok.pad_token_id!=tok.eos_token_id
    def wrap(s):return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True)
    marker='===question-migration-740912==='
    a,b=wrap(marker).split(marker)
    if not b.endswith('\n'):b+='\n'
    assert b.endswith('<|assistant|>\n')
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    letter_ids=[encode(' '+v) for v in LETTERS]
    assert all(len(v)==1 for v in letter_ids)
    letter_ids=[v[0] for v in letter_ids]
    assert len(set(letter_ids))==len(LETTERS)
    rows=[]
    for tid,rec in enumerate(pins['tasks']):
        root=folder(tid);f=root/'prompts.jsonl.gz'
        assert rec['prompts']==digest(f) and rec['name']==TASKS[tid]
        with gzip.open(f,'rt') as fp:values=[json.loads(z) for z in fp]
        n=SIZES[tid]
        assert len(values)==n
        suffix=b+(MC_PREFILL if tid<2 else '')
        padded=[a+v+suffix for i,u,v in values]
        assert [i for i,u,v in values]==list(range(n))
        num=np.array([u for i,u,v in values],dtype=np.int32)
        seq=tok(padded,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
        for i in range(0,n,101):
            assert wrap(values[i][2]).rstrip()==(a+values[i][2]+b).rstrip()
            for c in range(num[i]):assert encode(padded[i]+' '+LETTERS[c])==seq[i]+[letter_ids[c]]
        raw=np.array(list(map(len,seq)),dtype=np.int32)
        x=np.zeros((n,min(4096,max(raw))),np.int32)
        lengths=np.minimum(raw,4096)
        for i,tokens in enumerate(seq):
            if len(tokens)>4096:tokens=tokens[:2048]+tokens[-2048:]
            x[i,:len(tokens)]=tokens
        sp=((np.arange(x.shape[1])[None,:]<lengths[:,None])&np.isin(x,tok.all_special_ids)).sum(1)
        out=root/'tokens.npz'
        with out.open('xb') as fp:
            np.savez(fp,tokens=x,lens=lengths,choices=num,raw=raw,letters=np.array(letter_ids),special=sp)
        stats=dict(task=tid,dataset=TASKS[tid],n=n,max_raw=int(max(raw)),min=int(min(raw)),
                   truncated=int(sum(raw>4096)),tokens=int(lengths.sum()),max_special=int(max(sp)),min_special=int(min(sp)))
        print(stats)
        rows.append(stats)
        print(stamp(root/'tokens.json',dict(task=tid,input=digest(BASE/'input.json'),code=digest(__file__),
                files=hashes,file=digest(out),stats=stats,pad=tok.pad_token_id,eos=tok.eos_token_id,
                letters=letter_ids,start=a,end=suffix)))
    io.write('migration/tokens.csv',rows)


if __name__=='__main__':build()
