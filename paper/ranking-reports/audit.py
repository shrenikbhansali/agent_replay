"""Independent checks of the PDF's numeric tables and evidence links."""
from pathlib import Path
from fractions import Fraction as Q
from math import comb,ceil
from statistics import median
import hashlib,json,gzip
B=Path('build');root=Path('../..');E=root/'rank2/evidence'
def report(p):return json.loads((E/(p+'.json')).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p,h in json.loads((B/'inputs.json').read_text()).items():
    assert digest(root/p)==h
s=(B/'main.txt').read_text()
assert '??' not in s and 'Conclusion' in ''.join(s.split('\f')[:8])
def compact(x):return ' '.join(x.split()).replace(',','').replace('−','-')
txt=compact(s)
n=0
def check(*parts):
    global n
    a=compact(' '.join(map(str,parts)))
    assert a in txt, a
    n+=1
def pc(x,d=2):return f'{100*x:.{d}f}'
for m,t in [(5,32),(9,32),(10,32),(10,64),(11,64)]:
    d=json.loads(gzip.decompress((E/f'reporting/optimum_{t}_{m}.json.gz').read_bytes()))
    assert d['t']==t and d['m']==m
    # Derive the binding budget from the supplied interpolants.
    def w(k,j):return Q(comb(j,k-1),comb(t,k))
    def bound(k):
        a={int(i):Q(v) for i,v in d['coef'][str(k)].items()}
        e=sum(abs(v) for i,v in a.items() if i>1)/20000
        return e+sum(abs(w(k,j)-sum(c*w(i,j) for i,c in a.items())) for j in range(t))/2
    val,k=max((bound(i),i) for i in range(2,t+1))
    assert val==Q(d['radius'])
    check(t,m,f'{ceil(val*10**8)/10**6:.6f}',k)
names={'h7':'M1','h6':'M7','llama_gsm':'L-G','llama_math':'L-M'}
reg=report('generators/generator_audit')['records']
for k,title in names.items():
    mode='all' if 'llama' not in k else 'deployment'
    rec=reg[k]['counts'][k][mode]
    check(title,*[rec[x] for x in ['prefix','powers','uniform','exchange','ten']])
    u=report('generators/'+k+'_certification')['panels'][k][mode]
    for grid,raw in u['designs'].items():
        assert sum(a<=.001 for a in raw['bounds'])==rec[grid]
        assert max(raw['loss']['gap'])==max(raw['linear']['loss']['gap'])==max(raw['log']['loss']['gap'])==0
        if grid in ('powers','exchange'):
            check(title,'Powers' if grid=='powers' else 'Design',pc(max(raw['bounds'])),
             pc(raw['error']['mean'],3),pc(raw['linear']['error']['mean'],3),pc(raw['log']['error']['mean'],3))
    if k in ['h7','h6']:
        c=report('generators/'+k+'_cost')
        for b in ('384','1536','6144'):
            def deployed(key):
                return sum(sum(y*p for y,p in zip(c['folds'][1-i]['utility'],fold['methods'][key]['freq']))
                      for i,fold in enumerate(c['fixed'][b]['folds']))/2
            check(title,b,*[pc(deployed(k2)) for k2 in ['auc','f2','f8','f32','pair','cross','early','early8','halvepair','halveearly']])
panels={'ppe_math':'PPE MATH','ppe_mmlu_pro':'PPE MMLU-Pro','ppe_gpqa':'PPE GPQA','ppe_mbpp_plus':'PPE MBPP+',
        'ppe_ifeval':'PPE IFEval','college_math':'College','gaokao2023en':'GaoKao','olympiadbench':'Olympiad',
        'minerva_math':'Minerva','gsm':'GSM8K','math_extra':'MATH extra','rb':'RB2',**names}
cnt=cross=mat=0
for task,title in panels.items():
    z=report('census/'+task+'_census')
    x=[list(map(int,a)) for a in z['exact_num']]
    count=0;d=int(z['exact_den']);t=z['t']
    for i,a in enumerate(x):
        for b in x[:i]:
            q=[sum(comb(t-j-1,k-1)*(h-l) for j,(h,l) in enumerate(zip(a,b))) for k in range(2,t+1)]
            count+=int(max(q)>0>min(q))
            v=[Q(v,d*comb(t,k)) for k,v in enumerate(q,2)]
            mat+=int(min(v)<=Q(-1,100) and max(v)>=Q(1,100))
            cnt+=1
    cross+=count
    def risk(scores):
        winners=[i for i,v in enumerate(scores) if max(scores)-v<1.e-12]
        return max(max(a)-sum(a[i] for i in winners)/len(winners) for a in zip(*z['utility']))
    check(title,sum(z['class_counts']),z['clusters'],t,len(x),count,pc(risk([a[1] for a in z['utility']])),pc(risk(z['auc'])))
assert (cnt,cross,mat)==(589,64,2)
hist=[r for v in report('shape/histogram')['panels'].values() for r in v['rows']]
assert len(hist)==120 and sum(r['observed_monotone'] for r in hist)==16
assert pc(median(r['end'] for r in hist if r['feasible']),1)=='16.2'
import sys
sys.path.insert(0,str(root))
from rank2.rubric5 import OTHER,STRICT,display,margins
for a in [OTHER,STRICT]:
    for i in range(0,9,3):check(*a[i:i+3])
assert margins(display())['Moderate, median']>Q(258,10000)
r=(E/'rubric/report.md').read_text()
assert r.count('| strict |')==253 and r.count('| abstain |')==2
assert '| 3 |' in r and '| 5 |' in r
print('Verified',n,'table rows, analytical bounds, census, design files and measurement counts')
