"""Tokenize all eligible prompts with frozen local chat formats. Never open keys."""
from stats_io import *
from pros_paths import *
from transformers import AutoTokenizer
import gzip
import qa_data


def encode(tok_name,names,records):
    paths=[ROOT/'models'/s for s in names]
    files=['tokenizer.json','tokenizer_config.json','special_tokens_map.json']
    files+=['tokenizer.model','added_tokens.json'] if tok_name=='mistral' else ['vocab.json','merges.txt']
    hashes={}
    for f in files:
        vals=[digest(p/f) for p in paths]
        assert len(set(vals))==1,(tok_name,f)
        hashes[f]=vals[0]
    tok=AutoTokenizer.from_pretrained(str(paths[0]),local_files_only=True,trust_remote_code=False)
    def wrap(s):
        return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True)
    key='__X_452345435__'
    a,b=wrap(key).split(key)
    assert b.endswith('<|assistant|>\n') or b.endswith('<|assistant|>')
    if not b.endswith('\n'):b+='\n'
    # Score only valid, displayed, leading-space A...E. Check in context.
    fixed=a+'hello'+b+PREFIX
    ids=lambda t:tok.encode(t,add_special_tokens=False)
    letters=[]
    for l in qa_data.LETTERS[:5]:
        v=ids(fixed+' '+l)
        assert ids(fixed)==v[:-1]
        letters.append(v[-1])
    assert len(set(letters))==5
    text=[a+r['text']+b+PREFIX for r in records]
    seq=tok(text,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
    for i in set(range(0,len(text),97))|{len(text)-1}:
        assert wrap(records[i]['text']).rstrip()==(a+records[i]['text']+b).rstrip()
        for j,l in enumerate(qa_data.LETTERS[:5]):assert seq[i]+[letters[j]]==ids(text[i]+' '+l)
    desc=dict(files=hashes,models=names,wrapper=[a,b],prefill=PREFIX,letters=letters,tool=type(tok).__name__)
    print(tok_name,desc,max(map(len,seq)))
    return seq,desc


def run():
    input_hash=digest(DEST/'prompts.jsonl.gz')
    assert input_hash==load(DEST/'prepared.json')['prompts.jsonl.gz']
    with gzip.open(DEST/'prompts.jsonl.gz','rt') as f:rec=[json.loads(s) for s in f]
    assert len(set(q['uid'] for q in rec))==len(rec)
    prompts={};meta={}
    for name in sorted(set(TOKENS.values())):
        models=[v for k,pair in FAMILIES.items() if TOKENS[k]==name for v in pair]
        prompts[name],meta[name]=encode(name,models,rec)
    lens={name:np.array(list(map(len,r)),dtype=np.int32) for name,r in prompts.items()}
    mask=np.maximum.reduce(list(lens.values()))<=4096
    removed=[dict(uid=q['uid'],**{k:v[j] for k,v in lens.items()}) for j,q in enumerate(rec) if not mask[j]]
    if removed:write('pros_overlength.csv',removed)
    data=[r for r,h in zip(rec,mask) if h]
    uid=np.array([q['uid'] for q in data])
    task=np.array([u.split('/')[0] for u in uid])
    nopt=np.array([q['n'] for q in data],dtype=np.int8)
    files={}
    for name,seq in prompts.items():
        x=lens[name][mask]
        t=np.fromiter((a for keep,q in zip(mask,seq) if keep for a in q),dtype='<i4',count=int(x.sum()))
        key=name+'_prompts.npz'
        np.savez(DEST/key,nopt=nopt,tokens=t,lengths=x,letters=meta[name]['letters'])
        files[key]=digest(DEST/key)
        print(name,'active',len(data),'overlength',len(removed),'tokens',len(t),'longest',x.max())
    firsts={}
    for j,k in enumerate(FAMILIES):
        u=np.full(len(uid),-1,dtype=np.int8)
        for i,s in enumerate(SPLITS):
            ids=task==s
            assert ids.sum()>400
            u[ids]=np.random.default_rng([SEED,j,i]).integers(2,size=int(ids.sum()),dtype=np.int8)
            print(k,s,'firsts',np.bincount(u[ids]))
        assert np.all(u>=0)
        firsts[k]=u
    np.savez(DEST/'cohort.npz',uid=uid,task=task,nopt=nopt,**firsts)
    files['cohort.npz']=digest(DEST/'cohort.npz')
    np.savez(DEST/'first.npz',**{model:np.where(firsts[k]==i)[0] for k,pair in FAMILIES.items() for i,model in enumerate(pair)})
    files['first.npz']=digest(DEST/'first.npz')
    record=dict(files=files,stage='first',prompt_hash=input_hash,meta=meta,run_base=SEED,formats=TOKENS,
           source=digest(Path(__file__)),protocol=digest(ROOT/'notes/52_prospective.md'))
    (DEST/'first.json').write_text(json.dumps(record,indent=2)+'\n')
    print('first',digest(DEST/'first.json'))


if __name__=='__main__':run()
