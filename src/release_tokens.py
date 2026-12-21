"""Reapply the pre-existing 18-way classification protocol before sampling."""
from release import *
import stats_io as io
from transformers import AutoTokenizer


def run():
    decisions()
    info=load(BASE/'pool.json')
    assert info['definitions']==digest(ROOT/'src/release.py')
    assert info['pool']==digest(BASE/'pool.jsonl.gz')
    a,b=[load(inc.base_files(m)[1]) for m in inc.MODELS]
    for k in a:
        if k not in ('meta','model'):assert a[k]==b[k]
    for m in inc.MODELS:
        assert digest(ROOT/'models'/m/'tokenizer.json')==a['tokenizer']
    old=restore(inc.base_files('olmo1')[0],a['file'])
    prev={row_hash(old['tokens'][i,:q]) for i,q in enumerate(old['lengths'])}
    tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),local_files_only=True,trust_remote_code=False)
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False)
    header=encode(inc.PREFIX.rstrip());tail=encode(inc.SUFFIX)
    assert header==a['header'] and tail==a['tail']
    assert [encode(a0) for a0 in inc.ANSWERS]==[[j] for j in a['letters']]
    assert all(encode(inc.SUFFIX+a0)==tail+[i] for i,a0 in zip(a['letters'],inc.ANSWERS))
    assert a['pad']==tokenizer.eos_token_id and len(header)+160+len(tail)<=WIDTH
    print('exclusions',len(prev),len(header),len(tail),a['letters'])
    with gzip.open(BASE/'pool.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
    seen=set();records=[];files={}
    for t,name in enumerate(SETS):
        seq=[q for q in rows if q[0]==t]
        assert len(seq)==55000
        drop_prior=drop_dup=0
        x=np.full((N,WIDTH),a['pad'],np.int32)
        pos=[];labels=[];lens=[];raw=[]
        for i in range(0,len(seq),4096):
            group=seq[i:i+4096]
            enc=tokenizer([' '+q[2] for q in group],add_special_tokens=False,
                          return_attention_mask=False,verbose=False)['input_ids']
            for (_,j,s,y),tokens in zip(group,enc):
                text=header+tokens[:160]+tail
                h=row_hash(text)
                assert tokens and len(text)<=WIDTH
                if h in prev:drop_prior+=1;continue
                if h in seen:drop_dup+=1;continue
                seen.add(h)
                x[len(labels),:len(text)]=text
                pos.append(j);labels.append(y);lens.append(len(text));raw.append(len(tokens))
                if len(labels)==N:break
            if len(labels)==N:break
        assert len(labels)==len(set(pos))==N
        path=BASE/f'inputs_{t}.npz'
        with path.open('xb') as f:
            np.savez(f,x=x,length=np.array(lens,np.int32),raw=np.array(raw,np.int32),pos=pos,
                     key=np.array(labels,np.int16),letters=a['letters'],pad=a['pad'])
        files[str(t)]=digest(path)
        summary=dict(task=t,dataset=name,n=N,prior_tokens=drop_prior,duplicate=drop_dup,
                     examined=N+drop_prior+drop_dup,min=min(lens),max=max(lens),tokens=sum(lens),
                     padded=N*WIDTH,truncated=sum(int(v>160) for v in raw),
                     **{f'label{j}':v for j,v in enumerate(np.bincount(labels,minlength=18))})
        print(summary)
        records.append(summary)
    io.write('release/panels.csv',records)
    print(stamp(BASE/'tokens.json',dict(code=digest(__file__),previous=a['file'],files=files,
          source=digest(BASE/'pool.json'),panels=digest(RESULT/'panels.csv'))))


if __name__=='__main__':run()
