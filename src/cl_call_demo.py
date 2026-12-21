"""Export a local-only case browser for the paired JSON study. Never include source text."""
from cl_calls import *
from cl_delta import roll
from cl_calls_memory import extract
from cl_delta_report import DEST
from profile_memory import combinations_for,Memory
import argparse,csv,hashlib
import numpy as np
from collections import defaultdict

def read_csv(p):
    with p.open()as f:return list(csv.DictReader(f))
def prepare(model,label):
    d=DEST/('calls_'+model+label)
    costs=read_csv(d/'cost.csv')
    splits=sorted({int(r['seed'])for r in costs})
    stages=[k for k in STAGES if any(r['stage']==k for r in costs)]
    assert len(costs)==len(splits)*len(stages)*2
    drafts=defaultdict(list)
    for row in read_csv(d/'drafts.csv'):
        drafts[int(row['seed']),row['stage'],int(row['h']),row['tool'],int(row['u'])].append(row)
    result={};stats=defaultdict(list);ncheck=0
    for s in splits:
        spec=fetch(s,'schema');test=fetch(s,'test');probe=fetch(s,'probes')
        truth=fetch(s,'truth')['initial']
        out={};result[s]=out
        for k in BASE:
            seq=[r for r in test if r['tool']==k and r['cohort']=='primary'and r['user']==0]
            assert len(seq)==16
            out[k]=dict(query=[[r['item'],r['override']]for r in seq],
                        ix=roll('200 common order',s,k).sample(range(16),16),people=[])
            for u in range(B):
                alt=combinations_for(spec[k])
                y=[alt.index(tuple(people[u][k]))for people in truth]
                assert y[0]!=y[1]
                out[k]['people'].append(dict(y=y,runs={stage:[]for stage in stages}))
        for stage,h in product(stages,(0,1)):
            f=folder(model,s,h,stage);info=loads(f/'complete.json')
            record,=[r for r in costs if r['run']==f.name]
            assert info['scores']==sha(f/'scores.npy')
            rules,_=extract(spec,probe,np.load(f/'scores.npy',allow_pickle=False))
            policy=d/f'policy_{s}_{h}_{stage}.json'
            assert record['policy']==sha(policy)and rules['center']==loads(policy)
            for k in BASE:
                opts=combinations_for(spec[k]);fields=spec[k]['fields']
                for u in range(B):
                    person=out[k]['people'][u];y=person['y'][h]
                    cases=drafts[s,stage,h,k,u]
                    assert len(cases)==16
                    choices=[]
                    for j,r in enumerate(cases):
                        q=test[int(r['idx'])];user=q['name']
                        assert q['user']==u and q['tool']==k and out[k]['query'][j]==[q['item'],q['override']]
                        if r['choice']:
                            ans=execute(q,spec,r['choice'])
                            i=opts.index(tuple(ans['arguments'][k2]for k2 in fields[1:]))
                            assert int(ans==call(q,spec,opts[y]))==int(r['correct'])
                        else:
                            assert int(r['valid'])==int(r['correct'])==0
                            i=-1
                        choices.append(i)
                        if not q['override']:stats[stage].append([int(r['correct']),int(r['center']),int(r['render_center'])])
                    run=dict(calls=choices)
                    for method in ('center','raw'):
                        order=rules[method]['order'][k][user]
                        run[method]=order
                        memory=Memory(rules[method]);mistakes=0
                        for j in out[k]['ix']:
                            q=test[int(cases[j]['idx'])]
                            args=(user,q['key'],q['item'],q['override'])
                            proposal=memory.draft(*args)
                            bit=proposal==call(q,spec,opts[y])
                            memory.observe(*args,proposal,bit)
                            mistakes+=int(not bit)
                        assert memory.live[user,k]==[y]
                        run[method+'_errors']=mistakes;ncheck+=1
                    person['runs'][stage].append(run)
    stats={k:np.mean(v,axis=0).tolist()for k,v in stats.items()}
    for r in read_csv(d/'calls_mean.csv'):
        if r['tool']=='all'and r['kind']=='implicit':
            assert np.allclose(stats[r['stage']],[float(r[v])for v in ('correct','center','render_center')],atol=1e-10)
    print(model,ncheck,'streams generated from checked policies',flush=True)
    return dict(stats=stats,sets=result),{k:spec[k]for k in BASE}

def export(models,label,out):
    data={};schema=None
    for m in models:
        data[m],schema1=prepare(m,label)
        if schema is not None:assert schema1==schema
        schema=schema1
    package=dict(models=data,schema=schema)
    embedded=compact(package).replace('<',r'\u003c')
    assert 'Customer:'not in embedded and 'Request:'not in embedded
    template=(ROOT/'demo/template.html').read_text()
    assert template.count('<%DATA%>')==1
    html=template.replace('<%DATA%>',embedded)
    target=ROOT/'demo'/out
    target.write_text(html)
    print('exported',target.name,target.stat().st_size,sha(target),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--models',nargs='+',default=['olmo7','olmo1'])
    cli.add_argument('--label',default='')
    cli.add_argument('--out',default='memory.html')
    z=cli.parse_args()
    export(z.models,z.label,z.out)
