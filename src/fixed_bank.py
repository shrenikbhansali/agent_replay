"""A small deterministic per-function bank shared across all configurations, built before seeing a deployment."""
from api_data import ROOT,OUT,fn,sha,read,dump,order
from api_bank import completed,verify,bankfile
from api_lessons import loadlog,curriculum
from api_plan import planfile
from api_prompts import EXAMPLES
from collections import defaultdict
WRITERS=['page','mix','pairpage','pair']
def old(model,method):
    dst=completed(f'api266_dev_{model}_{model}_{method}_266_v0')
    verify(dst,['api_student.py','api_data.py','api_prompts.py','api_lessons.py','solver_student.py','solver_command.py','api_bank.py'])
    a=read(dst/'args.json');done=read(dst/'done.json')
    assert a['model']==model and a['method']==method and a['seed']==266 and a['bs']*a['steps']==1536
    assert done['inputs'][bankfile(model).name]==sha(bankfile(model))
    examples,pages=loadlog(model)
    ep,truth=curriculum(examples,pages,method,1536,266)
    records=read(dst/'curriculum.json')
    assert records==truth
    path=dst/'adapter'
    assert sha(path/'adapter_model.safetensors')==done['training']['adapter']
    return path,records
def consistency(model):
    seq={k:old(model,k)[1]for k in WRITERS}
    for a,b,c,d in zip(*seq.values()):
        assert a[0]==b[0]==c[0]==d[0]and a[3]==b[3]==c[3]==d[3]
        assert not a[1] and not b[1] and c[1]==d[1]
        assert a[2] and c[2] and b[2]==d[2]
    print(model,'same verified targets',len(seq['mix']),flush=True)
def archive(model):
    examples,pages=loadlog(model)
    small=defaultdict(list)
    for uid,r in examples.items():
        group=small[r['name']]
        if len(group)<2:group.append(uid)
    assert {v for keys in small.values()for v in keys}<=set(examples)
    return dict(small)
def contexts(model):
    ex,_=loadlog(model)
    ids=archive(model)
    docs=read(fn('all','pages'))
    bank={k:list(EXAMPLES[:2-len(keys)])+[(ex[u]['q'],k,None,ex[u]['arg'])for u in keys]for k,keys in ids.items()}
    assert all(len(r)==2 for r in bank.values())
    return docs,bank
def actions():
    for u,x in read(fn('single','tasks')).items():yield u,x['q'],[x['name']]
    plan=read(planfile('dev'))['plan']
    for u,x in read(fn('dev','tasks')).items():yield u,x['q'],[x['tools'][j]for j in plan[u]['orders']['olmo7'][1][:2]]
def requests(model):
    docs,bank=contexts(model)
    rows=list(actions())
    for recall in (0,1):
        for show in (0,1):
            batch=[]
            for u,q,names in rows:
                for j,k in enumerate(names):
                    if recall and k not in bank:continue
                    batch.append((f'{u}-{j}',(q,k,docs[k]if show else None,bank.get(k)if recall else None)))
            yield str(show+2*recall),batch
def inputs(model):
    return {p.name:sha(p)for p in [bankfile(model),fn('train','tasks'),fn('train','pages'),
         fn('single','tasks'),fn('dev','tasks'),fn('all','pages'),planfile('dev')]}
if __name__=='__main__':
    seq=list(actions())
    assert len(seq)==1613+538==len({j for j,q,names in seq})
    for m in ('olmo1','olmo7'):
        consistency(m)
        groups=archive(m)
        print('archive',len(groups),sum(map(len,groups.values())),[len(b)for k,b in requests(m)])
