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
assert '??' not in s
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
radii=[]
for name in panels:
    box=report('shape/'+name+'_shape')['records']['powers']['rows']
    band=report('census/'+name+'_census')['bands']['global_max'][0]
    for row in box:
        assert row['shapes']['box']['compatible']
        radii.append((row['shapes']['box']['worst'],band))
assert len(radii)==120 and sum(x>y for x,y in radii)==8
assert [pc(median(col)) for col in zip(*radii)]==['3.94','6.08']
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
import sys
sys.path.insert(0,str(root))
from rank2.verify_three import read_report
witness=report('verified_three')
assert read_report(witness['printed_bp'])=={k:v for k,v in witness.items() if k!='printed_bp'}
assert witness['winner']==1 and witness['closest_upper']==12
assert Q(witness['certified_pp'])>Q(579,1000)
assert Q(witness['error_pp'])==Q(171,3100)
for j,who in [(1,'Athene'),(12,'Nemotron')]:
    check(who,*[f'{x/100:.2f}' for x in witness['printed_bp'][j]])
assert max(a for i,a in enumerate(witness['centers_bp']) if i not in (1,12))==4592
assert report('ordinals')['common_shift_switches']==0
panels=report('ppe_dev')
assert set(panels)=={'ifeval','gpqa','mbpp_plus','math','mmlu_pro'}
for name,panel in panels.items():
    vals=panel['13']['full_scores']
    assert len(vals)==4
    leaders=[[i for i,v in enumerate(row) if max(row)-v<1e-10] for row in vals]
    assert len(leaders[0])==1 and leaders==[leaders[0]]*4
    if name=='ifeval':assert leaders[0]==[11]
ifeval=report('census/ifeval_robust')['cases']['release_fill']
assert ifeval['leaders'][1]==[12] and ifeval['leaders'][-1]==[11]
assert pc(ifeval['loss'])=='4.49'
print('Verified',n,'table rows, analytical bounds, census, design files and measurement counts')

# New claims. Tie the plotted trajectories, printed costs and empirical
# probabilities to promoted records. Source checks live in the verifiers.
assert 'Conclusion' in ''.join(s.split('\f')[:8])
a=report('gpqa_replay');q=report('verify_joint');b=report('verified_sixteen')
assert a['rows']==512 and a['decisions']==2560 and a['legal']==9550
assert a['endpoint']==139 and a['guarantee']==a['maximum_guarantee']==128
assert a['orders']==6227020800 and a['strict_union_bound']<1.514e-6
assert q['passed'] and q['joint']['variants']==169 and q['joint']['max_entries']==86
assert q['joint']['min_gain_pairs']==48 and q['joint']['min_loss_pairs']==50
assert q['coverage']['frozen_slots']==4445 and q['coverage']['shown_slots']==4330
assert Q(q['joint']['min_lead'])==Q(157,6) and Q(q['joint']['min_adjacent'])==Q(1,6)
assert q['within_generator']['passed'] and pc(Q(q['within_generator']['min_lead']).__float__()/512)=='1.79'
assert b['verified'] and b['cells_per_world']==208
assert b['archived_totals']==['493/2','243']
for i,(row,x,y) in enumerate(zip(b['worlds'],[250.5,241.5],[239,253])):
    assert row['lead_pp']==100*abs(x-y)/512 and row['difference_pp'][-1]==100*(x-y)/512
    assert max(abs(u-v) for u,v in zip(*[r['difference_pp'][:16] for r in b['worlds']]))<=.020000001
    check('Completion',chr(65+i),x,y,sum(row['swaps']))
check('Archived',246.5,243,0)
for name,prop in [('ppe_dev','full_scores')]:
    full=report(name)['gpqa']['13'][prop][3]
    assert max(x for j,x in enumerate(full) if j not in (1,12))*512==235
r=report('sources/ifeval_joint_risk')['results']['13']
assert [pc(r[key]['mean'][0]) for key in ['opponent_total','interaction','prompt_total','joint']]==['30.05','27.64','65.61','68.02']
assert pc(r['averaging_gain']['mean'][0],3)=='0.018'
x=json.load(open(root/'paper/extensions/crossfit.json'))['results']['ifeval']
assert [round(x[k],2) for k in ('switch','different_grade','averaged','redraw')]==[25.59,6.91,64.77,64.45]
assert round(json.load(open(root/'reviews/v4/extensions/prompt-control.json'))['ifeval']['prompts'][1],2)==16.91
a=report('opponent_assess');r=report('check_opponent')
assert r['passed'] and r['checked_curve_cells']==252 and r['verified_reports']==15
assert a['primary']['gain']==0 and not a['report_passed'] and pc(a['primary']['unif95'])=='7.34'
for name,val in [('design','11.02'),('powers','64.36'),('even','15.62'),('end','22.86')]:
    v=a['certified'][name]
    assert v['count']==9 and v['n']==39 and pc(v['max_bound'])==val
    assert v['max_loss']==v['max_linear']==v['max_log']==0
assert pc(a['certified']['pair']['max_loss'])=='7.79'
for name,val in [('en-ru','2.46'),('zh-en','1.49')]:
    assert pc(a['directions'][name]['fixed']['choices']['full']['regret'])==val
print('Verified two GPQA completions, both ladders, pairing probabilities, WMT22 and PDF length')

# Check both displayed endpoint extrapolations and common omitted cells.
for i in range(1,33):
    def wk(k):return Q(comb(32-i,k-1),comb(32,k))
    assert 2*wk(31)-wk(30)-wk(32)==Q((i==2)-(i==3),496)
centers=[2*c-b for _,b,c in witness['printed_bp']]
assert (centers[1],centers[12],max(centers[:1]+centers[2:12]))==(4815,4746,4591)
assert (witness['centers_bp'][1],witness['centers_bp'][12])==(4814,4745)
assert Q(69,100)-2*(Q(100,496)+Q(15,1000))==Q(199,775)>Q(256,1000)
for number in ['48.15','47.46','45.91','48.14','47.45','45.92','0.256','0.579']:
    assert number in txt
for name,target in [('h7',20),('h6',21)]:
    record=report('generators/'+name+'_certification')
    grids=record['grids']
    omitted=set(range(2,33)).difference(grids['powers'],grids['exchange'])
    assert len(omitted)==22
    rows=record['panels'][name]['all']['designs']
    assert [sum(rows[g]['bounds'][k-2]<=.001 for k in omitted) for g in ['powers','exchange']]==[12,target]
for name in ('h7','h6','llama_gsm','llama_math'):
    c=report('census/'+name+'_census')
    scores=c['utility']
    best=[m for m,row in enumerate(scores) if row[1]==max(v[1] for v in scores)]
    assert all(scores[j][k]==max(v[k] for v in scores) for j in best for k in range(1,32))
print('Verified the two-column certificate, 22 common omitted sizes and all four persistent leaders.')

h=report('shape/histogram')['panels']
incompatible=[(key,r['a']) for key,item in h.items() for r in item['rows'] if not r['feasible']]
assert sorted(incompatible)==[('ppe_mbpp_plus_census',i) for i in [8,9,11,12]]
r=report('census/ifeval_robust')['cases']
assert r['expanded']['models'][-3:]==['sl','sq','sn']
assert r['expanded']['n']==r['valid']['n']==510 and r['release_fill']['n']==512
assert r['expanded']['leaders'][1]==r['expanded']['leaders'][-1]==[15]
assert pc(r['valid']['loss'])=='4.71'
for name in ('h6','h7','llama_gsm','llama_math'):
    grids=report('generators/'+name+'_certification')['grids']
    assert grids['prefix']==[2,3,4,5,6] and grids['uniform']==[2,10,17,24,32]
for val in ['29.60','28.08','29.16','29.04']:
    assert val in txt and val in (root/'rank2/practice2.md').read_text()
print('Verified expanded-field and grid descriptions, historical transcription and shape exclusions.')

# Paired comparisons, synthetic rowwise ambiguity and the endpoint identity.
from patterns import verify as check_patterns
from gaps import census
left,right=check_patterns()
assert [[f'{float(row[k-1]*100):+.2f}' for k in (2,3,8,32)] for row in (left,right)]==[
    ['+3.23','+11.21','+41.40','+93.75'],['+3.23','-1.79','-23.09','-93.75']]
assert abs(b['worlds'][0]['difference_pp'][2]-b['worlds'][1]['difference_pp'][2])>.002
total,rows,widths,counts=census()
assert counts=={'all':[242,51,138,193,2,15,18,18,7,0],'both':[44,34,24,40,1,11,18,18,7,0],
    'M1':[22,16,12,20,1,6,9,9,4,0],'M7':[22,18,12,20,0,5,9,9,3,0],
    'L-G':[22,17,22,22,1,4,0,0,0,0],'L-M':[22,0,13,21,0,0,0,0,0,0]}
assert total is not None
for row in [('Strict winner proved',251,316,377),('Winner can change',264,199,138),
            ('Risk above 1 pp',183,109,80),('Proved among 58',38,58,58),
            ('PRM',69.52,73.07,74.95,76.16,77.08),('Skywork',69.09,71.95,73.08,73.38,73.56)]:
    check(*row)
for val in ['76.096','74.772','1.324','8.891','0.886','1.15','3.453','2.046']:
    assert val in txt,val
from coverage import main as check_coverage
check_coverage()
cells=json.loads(Path('map.json').read_bytes())
values=[row for groups in cells.values() for row in groups.values()]
assert len(values)==515 and [sum(c) for c in zip(*values)]==[251,316,377,58,2,8,15]
assert all(a<=c<=h and b<=d<=f<=g<=c for a,c,h,g,b,d,f in values)
assert 'Limitations' in ''.join(s.split('\f')[:8])

for name,c in [('M1',(16,1,6)),('M7',(18,0,5)),('L-G',(17,1,4))]:check(name,*c)
assert pc(median(x for x,y in widths))=='2.34'
assert pc(median(x['end'] for x in hist if x['observed_monotone']))=='9.25'
for number in ('138','193','242','515','93.75','7.7','9.25','2.34'):
    assert number in txt,number
for t in (4,16,32,64):
    for m in range(1,t):
        for i in range(1,m+2):
            value=sum((-1)**j*comb(m,j)*Q(comb(t-i,t-j-1),comb(t,t-j)) for j in range(m+1))
            assert value==Q((-1)**m*((i==m+1)-(i==m)),comb(t,m))
for m in (2,3,4):
    pp=Q(100,comb(32,m))+Q(2**m-1,200)
    assert f'{ceil(1000*pp)/1000:.3f}' in txt
print('Verified rowwise construction, paired reporting counts and general extrapolation at four widths.')

import sharp
sharp.audit()
for number in ('251','264','183','54','70','75','7.13'):
    assert number in txt,number
for v in [('M1',11,17,18),('M7',11,17,18),('L-G',20,19,20),('L-M',12,17,19)]:
    check(*v)
print('Verified sharp decision counts, both interpolation signs and four spacing rows.')

import fixed,sensitivity,pointcheck
assert pointcheck.check()==[97,128]
sr=sensitivity.run()
assert len([1 for _,_,g,_,w,_,_ in sr if g>w])==277
assert [sum(g>w and low[i]>0 for _,_,g,_,w,low,_ in sr) for i in range(3)]==[187,220,247]
assert sum(low[0]>w for _,_,g,_,w,low,_ in sr)==74
for val in ['23','30','185','0.877','3.309','1.905','277','220','247','128']:
    assert val in txt,val
from math import comb
p=report('census/ppe_ifeval_census')
old=[fixed.curve(p,j) for j in [10,11]]
for k,values in [(16,(111,110)),(25,(88,-31)),(28,(71,-36)),(32,(49,49))]:
    delta=Q(sum(v*comb(31-i,k-1) for i,v in enumerate(fixed.D)),510*comb(32,k))
    x=old[1][k]-old[0][k]
    assert tuple(round(10000*v) for v in (x,x-2*delta))==values
print('Checked pointwise counts and fixed-row lead arithmetic.')
