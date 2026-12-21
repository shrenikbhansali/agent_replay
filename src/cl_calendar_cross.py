"""Three-model report and independent aggregation directly from service-level cells."""
from cl_calendar_report import *
import csv,sys
from collections import Counter
FIELDS=('ordinary','F','R','all5','stale')
def check(m):
    dr=DEST/('calendar_'+m)
    def get(n):return list(csv.DictReader(open(dr/(n+'.csv'))))
    profile=get('detail');effects=get('effects')
    assert len(profile)==1200
    checked=0
    for ds,s,b in product(DSETS,SEEDS,BACKS):
        def subset(rows):
            return [r for r in rows if (r['ds'],int(r['seed']),r['back'])==(ds,s,b)]
        q=subset(profile)
        raw={(r['assignment'],r['service'],r['time']):r for r in q}
        assert len(raw)==100
        final=[r for r in q if r['time']=='4']
        assert len(final)==20
        services=set(k[1]for k in raw)
        assert len(services)==4
        for g in services:
            assert {r['age']for r in final if r['service']==g}==set('0123')|{'100'}
            assert len({r['n']for r in q if r['service']==g})==1
        for h in FIELDS:
            minima=[]
            for j in SCHEDULES:
                t=[r for r in final if r['assignment']==str(j)]
                assert len(t)==4
                minima.append(min(float(r[h])for r in t))
            a={('worst','worst_blocked'):np.mean(minima[:4]),('worst','worst_spread'):minima[-1],
               ('worst','worst_gain'):minima[-1]-np.mean(minima[:4])}
            for w in ['request','service']:
                def agg(rows):
                    return np.average([float(r[h])for r in rows],weights=[int(r['n'])if w=='request'else 1 for r in rows])
                for age in range(4):a[w,'age'+str(age)]=agg([r for r in final if r['age']==str(age)])
                a[w,'age3_minus_age0']=a[w,'age3']-a[w,'age0']
                a[w,'blocked']=agg([r for r in final if r['assignment']!='4'])
                a[w,'spread']=agg([r for r in final if r['assignment']=='4'])
                a[w,'spread_minus_blocked']=a[w,'spread']-a[w,'blocked']
                first=[r for r in final if r['age']=='3']
                first_time=[raw[r['assignment'],r['service'],'1']for r in first]
                a[w,'end_minus_own1']=agg(first)-agg(first_time)
            r={(x['weight'],x['term']):float(x[h])for x in subset(effects)}
            for k,v in a.items():
                assert abs(v-r[k])<1.e-10,(m,ds,s,b,h,k,v,r[k])
                checked+=1
    print(m,'checked service-level recomputation',checked)
def table(models=('olmo1','smol17','olmo7')):
    combined=[];sources={}
    for m in models:
        check(m)
        d=DEST/('calendar_'+m)
        cost=list(csv.DictReader(open(d/'cost.csv')))
        assert len(cost)==60
        ident={(r['ds'],r['seed'],r['back'],r['assignment']):r['multiset']for r in cost}
        if sources:assert sources==ident
        else:sources=ident
        for row in csv.DictReader(open(d/'means.csv')):
            combined.append(row)
            if row['back']=='other'and row['term']in ('age3_minus_age0','spread_minus_blocked','end_minus_own1','worst_gain')and row['weight']in ('request','worst'):
                print(m,row['ds'],row['term'],*(round(float(row[k])*100,2)for k in FIELDS+('F_min','F_max')))
    if len(models)>1:save(DEST/'calendar_cross.csv',combined)
if __name__=='__main__':
    if len(sys.argv)==1:table()
    else:
        for m in sys.argv[1:]:
            if not (DEST/('calendar_'+m)/'detail.csv').exists():collect(m)
        table(sys.argv[1:])
