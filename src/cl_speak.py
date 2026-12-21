"""Generate blind diagnostic requests based only on four service schemas and implicit probes."""
from cl_calls import *
from collections import Counter
METHODS=('olmo1','olmo7','olmo1full','olmo7full')
PHASES=('initial','shuffle','familiar','fresh')
SETUP=FOLDER/'override_proof.json'
def docket(s):
    original=fetch(s,'probes');schema=fetch(s,'schema')
    assert len(original)==320
    uses=[]
    for q in original:
        k=q['tool'];spec=schema[k]
        assert q['cohort']=='probe'and q['kind']=='implicit' and q['override']=={}
        assert q['prompt']==make_prompt(q,q['name'])
        if len(spec['options'])==1:continue
        assert len(spec['options'])==2
        for field,vs in zip(spec['fields'][1:],spec['options']):
            for v in vs:
                p=dict(q,kind='single',override={field:v})
                p['prompt']=make_prompt(p,p['name'])
                uses.append(p)
    assert len(uses)==1280
    return original+uses
def label(m,s):return f'speak_{m}_{s}'
def outputs(m,s):
    f,=ROOT.glob('runs/'+label(m,s)+'_*/complete.json')
    return f.parent
def identity(s,calls):
    return dict(source=sha(pick(s,'probes')),schema=sha(pick(s,'schema')),fp=fp(calls),
                prompts=fp([q['prompt']for q in calls]),n=len(calls))
def check():
    proofs={}
    for s in SEEDS:
        calls=docket(s);schema=fetch(s,'schema')
        assert len(set(q['prompt']for q in calls))==1600
        previous={q['prompt']for q in fetch(s,'test')}
        assert not previous.intersection(q['prompt']for q in calls)
        counts=Counter()
        for q in calls:
            k=q['tool'];spec=schema[k]
            for field,vals in zip(spec['fields'][1:],spec['options']):
                if field in q['override']:
                    assert q['override'][field]in vals
                    continue
                counts[q['name'],k,field]+=1
            assert q['prompt']==make_prompt(q,q['name'])
        assert len(counts)==20*7 and sorted(counts.values())==[4]*20+[12]*40+[16]*80
        proofs[str(s)]=identity(s,calls)
    if SETUP.is_file():assert loads(SETUP)==proofs
    else:SETUP.write_text(json.dumps(proofs,indent=2))
    print('verified 9600 prompts and balanced omissions',sha(SETUP))
if __name__=='__main__':check()

