"""363. Check the prefix boundary and every output. No disclosure of reference evaluations."""
from refresh import DEST363 as D,ROOT,read,write,sha,SEED,TASKS,BANK,get,tasks,PROMPTS,create
from refreshlm import complete,args,batches,tokenize
from schoollm import adjust
from draftcheck import parse
from pathlib import Path
import sys,json,collections,math
def name(s,v):return D/f'panel_{s}_{v}.json'
def inputs():return [ROOT/'src'/p for p in ('refreshcheck.py','draftcheck.py','refreshlm.py','schoolcheck.py')]+[BANK,TASKS]
def trusted(s,v):
    r=read(name(s,v));assert r['inputs']=={p.name:sha(p)for p in inputs()}
    return r
def prefix(s,tok,a):
    import torch
    from safetensors import safe_open
    d,r=complete(s,'adapt','fit')
    z=args(s,'adapt','fit')
    assert not r['cudnn'] and max(r['begin'],r['end'])<.025
    history=read(d/'train.json')
    dataset=tokenize(tok,a['examples'])
    sample=batches(SEED,len(dataset),steps=z.steps,batch=z.batch)
    assert history['steps']==sample and len(history['stats'])==z.steps==len(sample)
    assert sorted([i for b in sample for i in b][:len(dataset)])==list(range(len(dataset)))
    with safe_open(d/'adapter.safetensors',framework='pt',device='cpu')as f:
        n=0
        for key in f.keys():
            y=f.get_tensor(key)
            assert 'lora_'in key and y.dtype==torch.float32 and torch.isfinite(y).all()
            n+=y.numel()
        assert n==read(d/'environment.json')['tunable']
    for j,(indices,st)in enumerate(zip(sample,history['stats'])):
        assert st['lr']==adjust(j,z.steps,z.peak) and math.isfinite(st['grad']) and 0<st['loss']<100
        assert st['input']==sum(len(dataset[i][1])for i in indices)
        assert st['output']==sum(len(dataset[i][2])for i in indices)
    return dict(job=d.name,run=sha(d/'complete.json'),n=len(dataset),steps=z.steps,wall=r['elapsed'],
        peak=r['memory'],**{k:sum(q[k]for q in history['stats'])for k in ('input','output')})
def verify(s,v):
    from schoolcheck import verified_archive
    from transformers import AutoTokenizer
    from sql_write import pack,batches as chunks
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+s)),local_files_only=True,trust_remote_code=False)
    w,x,o=verified_archive('7',4)
    a,b=create()
    assert a==get(BANK)and b==get(TASKS)
    tr=set(w['stream'][:b['cut']]);dev=set(w['dev']);cal=set(b['probe']);requests=cal|dev
    assert requests.isdisjoint(tr)and b['probe']==w['stream'][b['cut']:]and b['dev']==w['dev']
    assert all(u in tr for u,p,g in a['examples'])
    for group,items in b['demos'].items():
        assert set(items)==requests
        for u,ids in items.items():
            assert len(ids)==3 and set(ids)<=tr
            assert len({w['work'][t]['db']for t in ids+[u]})==4
    training=prefix(s,tok,a)if v=='adapt'else {}
    jobs={};records={}
    for route in PROMPTS:
        d,r=complete(s,v,route)
        assert not r['cudnn']
        env=read(d/'environment.json')
        assert env['seed']==SEED and env['rank']==8 and env['target']=='full'and env['model']==read(ROOT/'env'/f'olmo{s}.json')
        z=pack(tasks(route),tok,3936)
        case=[json.loads(q)for q in (d/'outputs.jsonl').open()]
        assert len(case)==len(requests)==r['cost']['n']
        assert [q['uid']for q in case]==[u for u,p in z] and set(u for u,p in z)==requests
        assert r['cost']['input']==sum(len(p)for u,p in z)
        assert r['cost']['output']==sum(len(q['ids'])for q in case)
        assert r['cost']['exhausted']==sum(not q['eos']for q in case)
        i=0;uncut=0
        for grp in chunks(z,64,32768,160):
            m=len(grp);n=max(len(y['ids'])for y in case[i:i+m])
            uncut+=m*(len(grp[-1][1])+n);i+=m
        assert r['cost']['uncut']==uncut
        reg={};counts=collections.Counter()
        for q,(u,p)in zip(case,z):
            assert q['inp']==len(p)
            ids=q['ids'];end=q['eos']
            assert 1<=len(ids)<=160 and ids.count(tok.eos_token_id)==int(end)
            if end:assert ids[-1]==tok.eos_token_id
            else:assert len(ids)==160
            body=tok.decode(ids[:-1]if end else ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert body==q['response']
            sql,form=parse(body,end)
            reg[u]=dict(sql=sql,how=form,eos=end,inp=len(p),out=len(ids))
            counts[form]+=1
        jobs[route]=dict(job=d.name,run=sha(d/'complete.json'),forms=counts,wall=r['elapsed'],peak=r['memory'],cost=r['cost'])
        records[route]=reg
        print('verified',s,v,route,d.name,len(reg),counts,flush=True)
    path=name(s,v)
    assert not path.exists()
    print('frozen',s,v,write(path,dict(inputs={p.name:sha(p)for p in inputs()},fit=training,jobs=jobs,records=records)))
if __name__=='__main__':verify(*sys.argv[1:])
