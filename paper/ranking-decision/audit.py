"""Verify compiled table text independently of the display generator."""
from pathlib import Path
from fractions import Fraction
import hashlib,json,re
B=Path('build');root=Path('../..')
def get(p):
    return json.loads((root/p).read_text())
def report(p):
    return get('rank2/evidence/'+p+'.json')
for p,h in json.loads((B/'inputs.json').read_text()).items():
    assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h
s=(B/'main.txt').read_text()
assert '??' not in s and 'Conclusion' in ''.join(s.split('\f')[:8])
def compact(x):return ' '.join(x.split()).replace(',','').replace('−','-')
txt=compact(s)
n=0
def check(*parts):
    global n
    string=compact(' '.join(map(str,parts)))
    assert string in txt,string
    n+=1
def pc(x,d=2):return f'{100*x:.{d}f}'
order={'college_math':'College','gsm':'GSM','rb':'RB2'}
policies={'pair':'Pair','direct':'Direct','early':'Early','mixpair':'Mixed pair','halve':'Direct SH',
    'halveearly':'Early SH','halvepair':'Pair SH','blend':'Blend','correct':'Correct','small':'Four',
    'match':'Match','cross':'Cross','few':'Two negatives','blocks':'Groups','all':'All','longer':'Larger pool'}
U={m:[name] for m,name in policies.items()}
Q={m:[policies[m]] for m in list(policies)[:7]}
for task,title in order.items():
    x=report(f'decision/{task}_main')
    pilots=get('prereg/rank2_forecasts.json')['panels'][task]
    check(title,len(x['models']),x['selection']['t'],x['k'],pilots['pilot']['n'],x['selection']['n'],x['deployment']['n'])
    def score(m,b):return x['estimates'][b]['methods'][m]
    for name,vals in U.items():
        for b in ['48','192','384']:
            u=sum(p*v for p,v in zip(score(name,b)['freq'],x['utility']))
            assert abs(u-score(name,b)['utility'])<1e-11
            vals.append(pc(u))
    for name,vals in Q.items():
        q=score(name,'192')
        vals.extend([pc(q[k],1) for k in ('switch','disagree','within_half')]+[f"{q['completed']:.1f}"])
    primary='halveearly-halvepair'
    a=x['estimates']['192']['contrasts'][primary]
    forecast=pilots['predictions']['192']['contrasts'][primary]['gain']
    lo,lo95,_,_,_,hi95,hi=report(f'decision/{task}_bootstrap')['contrasts'][primary]['joint']['values']
    check(title,pc(forecast,3),pc(a['gain'],3),f'[{100*lo:.3f}, {100*hi:+.3f}]')
    check(title,*[pc(a[k]) for k in ['chosen_different','grade_different','mass_one_point_better','mass_one_point_worse']])
    slot=report(f'decision/{task}_slot')
    full=x if task=='rb' else report(f'decision/{task}_full')
    check(title,*[pc(v,3) for v in (slot['realized'],full['realized'],lo95,hi95)])
    check(title,*[pc(1-sum(p*p for p in pilots['diagnostic'][v]['freq']),1) for v in ('margin','joint','resample')],pc(score('pair','192')['switch'],1))
    if task=='rb':continue
    for k,h in [(x['deployment']['t'],1 if task=='college_math' else 4),(8,8)]:
        row=[title,k,h]
        for r in ['selection','deployment']:
            z=report('inverse/'+task+'_'+r+'_bands')['config'][f'{k}_{h}']['order']
            b=z['bands']
            rat=min(Fraction(int(right[0])-int(left[1]),int(z['d'])) for left,right in zip(b,b[1:]))
            row.append(f'{(100000*rat//1)/1000:.3f}')
        check(*row,max(band[2] for band in b),x['deployment']['n']*x['deployment']['t'])
for row in [*U.values(),*Q.values()]:check(*row)
assert n==42,n
print('Verified',n,'rendered table rows and all input digests')
