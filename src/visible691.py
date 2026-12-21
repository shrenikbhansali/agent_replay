"""Counterfactual first-turn retrieval visibility on the generated BFCL practice requests only."""
import sqlite3,os,sys,json,re,collections,math,functools,itertools,time
from trace499 import ROOT,Path,hx,put,sha
import numpy as np
P=ROOT/'external/cl-code/kratai-desci--research/learning-potential'
S=P/'data/split.json'
A=P/'src/lab/e17/rag.py'
B=P/'src/lab/e15/notes.py'
POOL={'practice-v'+str(i):P/'data/pool'/('practice-v'+str(i))/'BFCL_v4_multi_turn_base.json'for i in (3,4,5)}
OUT=ROOT/'results/program/691'
MODEL=ROOT/'models/minilm'
ENV=ROOT/'env/minilm.json'
DOC=ROOT/'notes/691_pre.md'
def load(p):return json.loads(p.read_bytes())
def pins():
    meta=load(ENV)
    assert meta['repo']=='sentence-transformers/all-MiniLM-L6-v2'
    assert all(sha(MODEL/f)==record['sha256']for f,record in meta['files'].items())
    return {str(t.resolve().relative_to(ROOT)):sha(t)for t in
             [DOC,Path(__file__),ROOT/'src/trace499.py',P/'LICENSE-DATA',P/'README.md',S,A,B,ENV,*POOL.values()]}
def questions():
    db=load(S);assert db['seed']==15
    ids=[tuple(v)for v in db['practice']];wanted=set(ids);del db
    assert len(ids)==len(wanted)==1200
    rows={}
    for s,file in POOL.items():
        with open(file)as src:
            for line in src:
                hit=re.search(r'"id"\s*:\s*"(multi_turn_base_[0-9]+)"',line)
                assert hit
                key=s,hit[1]
                if key not in wanted:continue
                v=json.loads(line)
                assert v['id']==key[1]and key not in rows
                texts=[' '.join(m['content']for m in turn if m['role']=='user')for turn in v['question']]
                assert texts and all(type(t)==str for t in texts)
                rows[key]=(s,tuple(sorted(v['involved_classes'])),texts)
    assert set(rows)==wanted
    return [rows[k]for k in ids]
def compute(rows,batch):
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    texts=[v for s,tools,t in rows for v in [' \n'.join(t),t[0]]]
    vectors=[];keys=[];seen=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch):
            q=tok(texts[i:i+batch],padding=True,truncation=True,max_length=256,return_tensors='pt')
            h=model(**q).last_hidden_state
            mask=q['attention_mask'].unsqueeze(-1).float()
            vec=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=-1)
            vectors.append(vec.numpy())
            for x,m in zip(q['input_ids'],q['attention_mask'],strict=True):
                ids=x[:int(m.sum())].tolist()
                keys.append(hx(ids));seen.append(len(ids))
    z=np.vstack(vectors);assert z.shape==(2400,384)and np.allclose(np.linalg.norm(z,axis=1),1)
    return z.reshape(1200,2,384),keys,seen
def rank(rows,vec,keys,lens):
    old=collections.defaultdict(list);records=[]
    for i,(pool,tools,texts)in enumerate(rows):
        before=old[tools]
        def closest(x,y):
            s=sorted(before,key=lambda j:-float(vec[j,y]@vec[i,x]))
            assert all(j<i and rows[j][1]==tools for j in s)
            return s[:3]
        records.append(dict(i=i,pool=pool,scope=hx(tools),nc=len(before),turns=len(texts),visible=keys[2*i]!=keys[2*i+1],
            tokens=[lens[2*i],lens[2*i+1]],complete=closest(0,0),initial=closest(1,0),both=closest(1,1)))
        old[tools].append(i)
    return records
def scores(rows):
    groups={}
    for s in ['all',*POOL]:
        subset=[r for r in rows if s=='all'or r['pool']==s]
        use=[r for r in subset if r['nc']>0];many=[r for r in subset if r['nc']>=4]
        compare=lambda x,y:dict(first=sum(r[x][0]!=r[y][0]for r in use),
            change=sum(set(r[x])!=set(r[y])for r in many),
            intersection=dict(collections.Counter(str(len(set(r[x])&set(r[y])))for r in many)))
        groups[s]=dict(n=len(subset),any=len(use),many=len(many),visible=sum(r['visible']for r in subset),lengths=dict(collections.Counter(str(r['turns'])for r in subset)),
            classes=len(set(r['scope']for r in subset)),initial=compare('initial','complete'),
            both=compare('both','complete'),historical=compare('both','initial'))
    return groups
def run(mode):
    assert mode in ('one','pack')
    tic=time.monotonic();sig=pins();rows=questions();print('practice',len(rows),flush=True)
    vect,ids,lens=compute(rows,1 if mode=='one'else 32)
    result=rank(rows,vect,ids,lens)
    summary=scores(result)
    print(mode,summary['all'],flush=True)
    assert pins()==sig
    checks={}
    if mode=='pack':
        first=load(OUT/'one.json');assert sig==first['pins']and first['tokenized']==hx(ids)
        base=first['rows']
        for name in ['complete','initial','both']:
            checks[name]=dict(top=sum(r[name][:1]!=s[name][:1]for r,s in zip(result,base,strict=True)),
                        ordered=sum(r[name]!=s[name]for r,s in zip(result,base,strict=True)))
        checks['parent']=sha(OUT/'one.json')
    print('verified',put(OUT/(mode+'.json'),dict(job=os.environ['SLURM_JOB_ID'],pins=sig,tokenized=hx(ids),meta=hx(rows),
         rows=result,summary=summary,compare=checks,seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
