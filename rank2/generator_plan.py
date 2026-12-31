"""Source predictions for the prospective alternate-generator tests."""
from rank2.source_transfer import sha,ROOT
import json
from itertools import combinations
from math import comb
P=ROOT/'prereg/rank2_generators.md'
SCREEN=ROOT/'rank2/evidence/generator_screen.json'
AIMS=ROOT/'prereg/rank2_generators.json'
TASKS={'h7':('qwen2.5-1.5b-h7','math-test','math_extra'),
       'h6':('qwen2.5-math-7b','math-test','math_extra'),
       'llama_gsm':('llama3.2-3b','gsm8k-test','gsm'),
       'llama_math':('llama3.2-3b','math500','math_extra')}
def forecast():
    screen=json.loads(SCREEN.read_text())
    dest=dict(plan=sha(P),screen=sha(SCREEN),targets={})
    for i,(task,(g,stratum,ref)) in enumerate(TASKS.items()):
        models=screen['shared_with_main'][g]
        p=ROOT/('rank2/evidence/curves/gsm_deployment_curve.json' if ref=='gsm' else 'rank2/evidence/transfer/math_extra_transfer.json')
        z=json.loads(p.read_text());z=z if ref=='gsm' else z['curve']
        sub=[z['models'].index(m) for m in models]
        y=[z['utility'][a] for a in sub]
        num=[[sum(comb(31-h,k)*int(a) for h,a in enumerate(z['exact_num'][j])) for k in range(32)] for j in sub]
        v={f'{a}_{b}':dict(sign=[(x>q)-(x<q) for x,q in zip(num[a],num[b])],
             gap=[x-q for x,q in zip(y[a],y[b])]) for a,b in combinations(range(len(y)),2)}
        dest['targets'][task]=dict(models=models,setting=g,stratum=stratum,domain=ref,digest=sha(p),
            utility=y,auc=[z['auc'][a] for a in sub],source_pairs=v,seed=12600000+10000*i,
            winner='prm-7b',gap_growth='positive' if i<2 else None,
            certify_change='positive' if i<2 else None,stress_auc='sky-8b' if not i else None,
            stress_eight='prm-7b' if not i else None)
    return dest
if __name__=='__main__':
    with AIMS.open('x') as f:json.dump(forecast(),f,indent=2);f.write('\n')
