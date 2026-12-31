"""Produce zero-target-data forecasts from the two primary deployment fields."""
from pathlib import Path
from math import comb
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
TASKS=('gaokao2023en','minerva_math','olympiadbench','math_extra')
def source(task):
    assert task in TASKS
    return 'gsm' if task=='math_extra' else 'college_math'
def seed(task):return 10260000+100000*TASKS.index(task)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def predict():
    from itertools import combinations
    result=dict(plan=sha(ROOT/'prereg/rank2_transfer.md'),sources={},targets={})
    for task in TASKS:
        src=source(task)
        p=ROOT/f'rank2/evidence/curves/{src}_deployment_curve.json'
        x=json.loads(p.read_text())
        t=x['t']
        grid=[[sum(int(z)*comb(t-1-i,k) for i,z in enumerate(row)) for k in range(t)] for row in x['exact_num']]
        def sign(a,b):return int(a>b)-int(a<b)
        signs={f'{i}_{j}':[sign(a,b) for a,b in zip(grid[i],grid[j])] for i,j in combinations(range(x['j']),2)}
        result['sources'][src]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p),models=x['models'],signs=signs,
            exact_maxima=x['leaders'],utility=x['utility'],auc=x['auc'],
            identical_k_auc=[j for j,a in enumerate(x['auc']) if a==max(x['auc'])])
        result['targets'][task]=dict(source=src,seed=seed(task),
             preferred=x['models'][x['leaders'][1][0]],mixed_minus_pair='positive' if src=='college_math' else 'nonpositive',
             predicted_F2_max_loss_below=.01)
    return result
if __name__=='__main__':
    x=predict()
    print(x['targets'])
    with (ROOT/'prereg/rank2_transfer_source.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
