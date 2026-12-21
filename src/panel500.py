"""Prepare real supervised streams and a separate response-free diagnostic file."""
from trace499 import ROOT,OUT as INV,read,SRC,HASH,norm,hx,zipfile,sha,put,TASKS,json,os,Path,collections
OUT=ROOT/'results/program/500'
MODELS=('olmo7','zd')
ORDERS={'1':TASKS,'2':tuple(TASKS[i]for i in (5,6,1,7,0,3,2,4))}
STUDY=OUT/'split.json'
ROWS=OUT/'training.json'
PROBES=OUT/'probes.json'
ANSWER=OUT/'hidden.json'
KEY=50327
def load(p):return json.loads(p.read_text())
def tok(m):
    from transformers import AutoTokenizer
    assert m in MODELS
    z=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    if z.pad_token_id is None:z.pad_token_id=z.eos_token_id
    return z
def encode(tr,rows):
    prompts=[tr.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)for r in rows]
    ids=tr(prompts,add_special_tokens=False,verbose=False).input_ids
    return [(p if len(p)<=1024 else p[:512]+p[-512:],len(p))for p in ids]
def target(tr,rows):
    answers=tr([x['answer']for x in rows],add_special_tokens=False,verbose=False).input_ids
    return [((a+[tr.eos_token_id])[:512],len(a)+1)for a in answers]
def pin():
    return {p.name:sha(p)for p in [Path(__file__),ROOT/'src/trace499.py',INV/'inventory.json',ROOT/'notes/500_pre.md',*(ROOT/f'env/{m}.json' for m in MODELS)]}
def public(part):
    assert part in (ROWS,PROBES,ANSWER)
    d=load(STUDY);assert d['files']==pin()and d[part.name]==sha(part)
    return load(part)
def candidate(z,t):
    data,key=read(z,'5000',t)
    assert key==load(INV/'inventory.json')['versions']['5000'][t]['sha256']
    groups=collections.defaultdict(list)
    for j,x in enumerate(data):
        if x['answer'].strip()and norm(x['prompt']):groups[norm(x['prompt'])].append(j)
    for p in sorted(groups,key=lambda w:hx([KEY,t,w])):
        js=groups[p]
        if len({data[i]['answer']for i in js})>1:continue
        yield {'id':t+':'+str(js[0]),'prompt':data[js[0]]['prompt'],'answer':data[js[0]]['answer']}
def assemble():
    assert sha(SRC)==HASH
    inv=load(INV/'inventory.json')
    assert inv['src']==sha(ROOT/'src/trace499.py')and inv['id']==HASH
    tks={m:tok(m)for m in MODELS}
    desc=dict(files=pin(),source=HASH,order=ORDERS,datasets={})
    seen={m:set()for m in MODELS};seen['norm']=set()
    train={};dev={};secret={}
    with zipfile.ZipFile(SRC)as z:
        for t in TASKS:
            stream=iter(candidate(z,t));keep=[];collide=0
            while len(keep)<264:
                rows=[next(stream)for _ in range(264-len(keep))]
                tokens={m:encode(tr,rows)for m,tr in tks.items()}
                for j,x in enumerate(rows):
                    keys={m:tuple(v[j][0])for m,v in tokens.items()}
                    keys['norm']=norm(x['prompt'])
                    if any(v in seen[m]for m,v in keys.items()):collide+=1;continue
                    for m,v in keys.items():seen[m].add(v)
                    keep.append(x)
            train[t]=keep[:200]
            dev[t]=[dict(id=x['id'],prompt=x['prompt'])for x in keep[200:]]
            secret.update({x['id']:x['answer']for x in keep[200:]})
            desc['datasets'][t]={'collisions':collide}
            for m,tr in tks.items():
                u=encode(tr,keep);v=target(tr,train[t])
                assert all(a and b for a,b in u+v)
                assert len({tuple(p) for p,w in u})==264
                obj=dict(train_input=sum(len(p) for p,w in u[:200]),train_output=sum(len(p) for p,w in v),
                    input_cut=sum(w>1024 for p,w in u[:200]),output_cut=sum(w>512 for p,w in v),
                    test_cut=sum(w>1024 for p,w in u[200:]),test_input=sum(len(p) for p,w in u[200:]),
                    probe_key=hx(u[200:]),train_key=hx([u[:200],v]))
                desc['datasets'][t][m]=obj
                print(t,m,collide,*(obj[k]for k in ('train_input','train_output','input_cut','output_cut','test_cut')),flush=True)
    assert len(secret)==512 and all(len(s)==2112 for s in seen.values())
    for f,x in [(ROWS,train),(PROBES,dev),(ANSWER,secret)]:desc[f.name]=put(f,x)
    print('pinned',put(STUDY,desc))
if __name__=='__main__':
    os.umask(0o077)
    assemble()
