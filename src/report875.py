"""Recreate the release-budget tables and check the two paired contrasts."""
import csv,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/program/875'
def read(p,k):
    f=p/(k+'.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'checked.json').read_text())['files'][k]
    with f.open()as source:return list(csv.DictReader(source))
def pct(x):return ('%.2f'%(100*float(x))).replace('-','−')
def numeric(x):return '%.1f'%float(x)
def ci(x):return pct(x['estimate'])+' ['+pct(x['lo'])+', '+pct(x['hi'])+']'
def assemble(d,m):
    p=DATA/d/('olmo'+m)
    means=read(p,'means');comparisons=read(p,'paired')
    domain={'ste':'STE','home':'ALFWorld','service':'SGD'}[d]
    link='['+domain+'](../results/program/875/'+d+'/olmo'+m+'/means.csv)'
    delta='[Paired results](../results/program/875/'+d+'/olmo'+m+'/paired.csv)'
    fits=list(dict.fromkeys(x['fit']for x in means))
    orders=list(dict.fromkeys(x['order']for x in means))
    a={(x['order'],x['pre'],x['fit'],x['quota'],x['clock'],x['priority']):x for x in means}
    assert len(a)==len(means)==len(orders)*3*3*29
    def step(v,q='25',e='50',s='all'):
        def pick(k,l,budget=q):return a[s,e,v,budget,k,l]
        def gap(k,l,b,c):
            t,=[x for x in comparisons if (x['order'],x['pre'],x['fit'],x['base'],x['quota'],x['cap'],x['clock'],x['priority'],x['schedule'],x['rank'])==(s,e,v,v,q,q,k,l,b,c)]
            assert abs(float(pick(k,l)['estimate'])-float(pick(b,c)['estimate'])-float(t['estimate']))<1e-10
            return t
        no=pick('none','none','0');full=pick('all','all','100')
        u=pick('proportional','uniform');early=pick('early','uniform');recent=pick('early','recent')
        for k in (u,early,recent):assert k['display']==recent['display']
        assert early['search']==early['display']
        fixed=max((x for idx,x in a.items()if idx[:4]==(s,e,v,q)and x['priority']=='uniform'),key=lambda x:float(x['estimate']))
        return [pct(k['estimate'])for k in (no,u,early,recent,full)],gap('early','uniform','proportional','uniform'),gap('early','recent','early','uniform'),recent,fixed
    def row(*args):return '| '+' | '.join(args)+' |'
    changes=[];other=[];orders_out=[];bills=[]
    for v,descr in zip(fits,['mixed','direct','assisted']):
        y,early,recent,r,f=step(v)
        changes.append(row(link,descr+' ('+v+')',*y,ci(early),ci(recent)))
        if v==fits[0]:
            bills.append(row(domain,pct(r['display']),pct(r['search']),numeric(r['inputs']),numeric(r['outputs']),f['clock'],pct(f['estimate']),pct(recent['p05']),pct(recent['p95'])))
            for s in orders[:-1]:
                u,x,w,c,_=step(v,s=s)
                orders_out.append(row(domain,s,*u[1:4],ci(w)))
            for e in ['25','50','75']:
                for q in ['25','50','75']:
                    u,x,w,c,_=step(v,e=e,q=q)
                    other.append(row(domain,e,q,*u[1:4],ci(w)))
    return changes,other,orders_out,bills,domain+' '+delta
def header(*names):return '| '+' | '.join(names)+' |\n|'+'---|'*len(names)
def main(m):
    assert m in ('7','1')
    domains=['ste','home','service']
    content=[assemble(d,m)for d in domains if (DATA/d/('olmo'+m)/'checked.json').exists()]
    mainrows,other,ordered,cost,refs=zip(*content)
    def allrows(t):return '\n'.join(x for group in t for x in group)
    title='# Serving each request once with OLMo 2 '+m+'B'
    report=[title,'[Protocol](874_pre.md) · [Schedules](../src/traffic874.py) · [Scoring](../src/pay875.py) · [Tables](../src/report875.py) · '+' · '.join(refs)]
    if len(content)<3:report.append('The five-order dialogue score is still pending.')
    report+=['## A quarter of the requests may receive examples',
             'Half the traffic arrives before the weight update in expectation. We show percentages for whole calls or completed games. P gives each phase a proportional quota. E spends the quota on the earlier phase first. Both rank randomly within phase. R uses E and gives priority to queries whose nearest example arrived at this release. None and All use no examples or always use examples. Both fall outside the budget comparison. Paired differences are in percentage points.',
             header('Tasks','Practice','None','P','E','R','All','E − P','R − E')+'\n'+allrows(mainrows),
             '## Cost and variation for the mixed learner',
             'R uses additional searches. Display and search are percentages. Tokens are the generated decision and its prompt. The best clock is selected in hindsight among three schedules with random priority. P05 and P95 are percentiles of R − E over 256 simulated streams, pairing the same stream indexes across orders. These describe traffic variation.',
             header('Tasks','Display','Search','Input','Output','Best clock','Score','P05','P95')+'\n'+allrows(cost),
             '## Breakdowns by order for the mixed learner',header('Tasks','Order','P','E','R','R − E')+'\n'+allrows(ordered),
             '## Sensitivity for the mixed learner',header('Tasks','Early (%)','Quota (%)','P','E','R','R − E')+'\n'+allrows(other),
             'The 95% percentile intervals resample API names within introduction batches, rooms, or dialogues within service, 10,000 times with paired policy contrasts. They condition on the original scheduling decisions, fits and curricula. Requests are weighted equally. Longer dialogues contribute more decisions. The 256 schedules are simulations on the same development requests.']
    (ROOT/'notes'/('875_'+m+'b.md')).write_text('\n\n'.join(report)+'\n')
if __name__=='__main__':
    for m in sys.argv[1:]:main(m)
