"""Prepare frozen XNLI fields without measuring any model."""
from xn import *
from transformers import AutoTokenizer
from collections import defaultdict,Counter
import csv,io,zipfile
import stats_io

def fields():
    assert digest(RAW)==SHA
    groups=defaultdict(list)
    with zipfile.ZipFile(RAW) as arc:
        with arc.open('XNLI-1.0/xnli.test.tsv') as f:
            for x in csv.DictReader(io.TextIOWrapper(f,encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE):
                if x['language'] in LANGS:
                    assert x['gold_label'] in LABELS[1] and x['genre'] in GENRES
                    groups[x['language']].append(x)
    ref=groups['en']
    pick=indices()
    assert len(pick)==len(set(pick))==5000
    rows=[];stats=[]
    for lang in LANGS:
        rs=groups[lang]
        assert len(rs)==5010
        for j in pick:
            row=rs[j]
            assert row['sentence1'].strip() and row['sentence2'].strip()
            rows.append(row)
        stats.append(dict(lang=lang,n=5000,
            id_disagreement=sum(rs[j]['pairID']!=ref[j]['pairID'] for j in pick),
            key_disagreement=sum(rs[j]['gold_label']!=ref[j]['gold_label'] for j in pick),
            genre_disagreement=sum(rs[j]['genre']!=ref[j]['genre'] for j in pick),
            raw_duplicate=5000-len({(rs[j]['sentence1'],rs[j]['sentence2']) for j in pick})))
    assert len(rows)==N
    lang=np.asarray([LANGS.index(x['language']) for x in rows],np.int16)
    genre=np.asarray([GENRES.index(x['genre']) for x in rows],np.int16)
    key=np.asarray([LABELS[1].index(x['gold_label']) for x in rows],np.int16)
    h=save(BASE/'keys.npz',t0=lang,t1=key)
    clean=lambda x:' '.join(x.split())
    pairs=[(clean(x['sentence1']),clean(x['sentence2']))for x in rows]
    return pairs,dict(lang=lang,genre=genre,position=np.tile(pick,10)),h,stats


def tokenize(tok,task,pairs,meta,stats):
    def wrap(s):
        return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True)
    marker='XXXX17410XXXX'
    start,end=wrap(marker).split(marker)
    if not end.endswith('\n'):end+='\n'
    a=start+prefix(task);b='\nHypothesis: ';d=end+PREFILL
    tail='<|assistant|>\n'+PREFILL
    assert d.endswith(tail)
    encode=lambda x:tok.encode(x,add_special_tokens=False)
    cut=encode(tail)
    letters=[]
    for v in string.ascii_uppercase[:len(LABELS[task])]:
        q=encode(tail+' '+v)
        assert q[:-1]==cut
        letters.append(q[-1])
    assert len(set(letters))==len(letters)
    x=np.zeros((N,WIDTH),np.int32)
    raw=np.zeros(N,np.int32);lens=np.zeros(N,np.int32)
    for i in range(0,N,1024):
        seq=[a+u+b+v+d for u,v in pairs[i:i+1024]]
        z=tok(seq,add_special_tokens=False,return_attention_mask=False,return_offsets_mapping=True,verbose=False)
        for j,(ids,offsets) in enumerate(zip(z['input_ids'],z['offset_mapping']),i):
            u,v=pairs[j]
            assert ids[-len(cut):]==cut
            if j%1031==0:
                assert wrap(prefix(task)+u+b+v).rstrip()==(a+u+b+v+end).rstrip()
                for h,letter in enumerate(letters):
                    assert encode(seq[j-i]+' '+string.ascii_uppercase[h])==ids+[letter]
            raw[j]=len(ids)
            if len(ids)>WIDTH:
                # Remove tail tokens strictly in the two fields. Preserve
                # the framing and at least one content token in each field.
                k=len(a);l=k+len(u);m=l+len(b);r=m+len(v)
                A=[idx for idx,(s,t) in enumerate(offsets) if s>=k-1 and t<=l and t>s]
                B=[idx for idx,(s,t) in enumerate(offsets) if s>=m-1 and t<=r and t>s]
                drop=set()
                while len(ids)-len(drop)>WIDTH:
                    large=A if len(A)>=len(B) else B
                    assert len(large)>1
                    drop.add(large.pop())
                ids=[h for t,h in enumerate(ids) if t not in drop]
                assert len(ids)==WIDTH and ids[-len(cut):]==cut
            x[j,:len(ids)]=ids;lens[j]=len(ids)
    assert lens.min()>0
    seen=set()
    for j,rec in enumerate(stats):
        ix=np.flatnonzero(meta['lang']==j)
        keys=[x[i,:lens[i]].tobytes() for i in ix]
        rec.update({f'{TASKS[task]}_{k}':v for k,v in dict(duplicates=len(keys)-len(set(keys)),across=len(set(keys)&seen),
            truncated=int((raw[ix]>WIDTH).sum()),max=int(raw[ix].max()),tokens=int(lens[ix].sum())).items()})
        seen.update(keys)
    print(TASKS[task],len(seen),'distinct,',int((raw>WIDTH).sum()),'truncated, max',int(raw.max()),letters)
    info=save(path(task),x=x,lens=lens,raw=raw,letters=np.asarray(letters,np.int64),**meta)
    return info,dict(start=a,separator=b,end=d,letters=letters)


def prepare():
    check_plan();REPORT.mkdir(exist_ok=True,parents=True)
    pairs,meta,h,stats=fields()
    files={};models={}
    for size in (1,7,13):
        for m in names(size):
            man=load(ROOT/'env'/(m+'.json'))
            assert man['model_type']=='olmo2'
            models[m]=digest(ROOT/'env'/(m+'.json'))
            for file in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','merges.txt','vocab.json'):
                v=digest(ROOT/'models'/m/file)
                assert v==man['files'][file]['sha256']==files.setdefault(file,v)
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo1'),local_files_only=True,trust_remote_code=False)
    assert tok.is_fast
    tokens={};prompt={}
    for task in (0,1):
        tokens[str(task)],prompt[str(task)]=tokenize(tok,task,pairs,meta,stats)
    stats_io.write('xnli/inputs.csv',stats)
    left=sorted(set(range(5010))-set(indices().tolist()))
    print(stats)
    print(stamp(PREP,dict(raw=SHA,plan=digest(PLAN),preparation={f:digest(ROOT/'src'/f) for f in ('xn.py','xn_prepare.py')},
            omit=left,tokens=tokens,keys=h,models=models,files=files,prompt=prompt,stats=stats)))


if __name__=='__main__':prepare()
