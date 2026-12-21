"""Rebuild the main replay contrasts from the actual optimizer traces, without assignment keys."""
import sqlite3,os,sys,csv,collections,statistics,itertools
import held748 as prior
from held748 import ROOT,Path,fitted,src,data,grade,load,put,hx,sha,write
OUT=ROOT/'results/program/766'
def read(f):
    with f.open()as h:return list(csv.DictReader(h))
def infer(log,teaching):
    signs={};incoming=collections.Counter();later=collections.defaultdict(collections.Counter)
    rows=[];replays=0
    assert len(log)==4
    for i,part in enumerate(log):
        assert len(part['trace'])==[36,78,72,78][i]
        for step in part['trace']:
            pairs=[]
            for entry in step['keys']:
                key,bit=entry.rsplit('.',1);sign=2*int(bit)-1
                assert sign in (-1,1)
                x=teaching[key]
                assert x['at']<=i
                if i==x['at']:incoming[key,sign]+=1
                else:
                    later[x['action']][sign]+=1;replays+=1
                pairs.append((key,x['at']==i,sign))
            assert len(pairs)==16 and sum(q[2]for q in pairs)==0
            rows.append([(k,z if new else 0)for k,new,z in pairs])
    assert replays==1824 and len(later)==37 and len(incoming)==2400
    assert all(incoming[k,j]==1 for k,j in itertools.product(teaching,[-1,1]))
    for skill,amount in later.items():
        x,y=amount[1],amount[-1]
        assert min(x,y)==0 or x==y
        signs[skill]=int(x>y)-int(y>x)
    return signs,hx(rows)
def audit(m,d):
    p=prior.OUT/m/(d+'_AO');f=p/'checked.json';cert=load(f)
    for k,z in cert['files'].items():assert sha(p/(k+'.csv'))==z
    runs={}
    for seed,h,v in itertools.product(d,'AO',src.CELLS):
        a=src.config(m,h+seed,v);q=fitted.dest(a)/'checked.json'
        assert sha(q)==cert['models'][h+seed+v]
        runs[seed,h,v]=a
    teaching={q['key']:q for q in src.old.state(3)[1]};assert len(teaching)==1200
    truth={x['key']:x for x in data.fetch('reference')}
    assert len(truth)==1169
    queries={r['key']:r['q']for r in data.fetch('questions')}
    table={};classes={};costs=[];results=[];schedules={};recovered={}
    for key,a in runs.items():
        seed,h,v=key
        records,z,stamp=fitted.access(a)
        run=fitted.folder(a,z['job'])
        raw=load(run/'results.json')
        assert z['out']==sha(run/'results.json')
        signs,sig=infer(raw,teaching)
        assert schedules.setdefault('all',sig)==sig
        assert all(s==0 for s in signs.values())if v=='B'else collections.Counter(signs.values())=={0:1,-1:18,1:18}
        assert recovered.setdefault(v,signs)==signs
        if v.startswith('Y'):assert all(recovered['X'+v[-1]][c]==-s for c,s in signs.items())
        totals={x:sum(t[x]for b in raw for t in b['trace'])for x in ('inp','out','padded')}
        costs.append(dict(model=m,seed=a.seed,draw=seed,kind=h,arm=v,job=z['job'],**totals))
        assert schedules.setdefault(('labels','all'),totals['out'])==totals['out']
        assert schedules.setdefault(('budget',h),totals['inp'])==totals['inp']
        r=records[-1]
        assert set(r['routes'])==set(queries)
        for k,q in truth.items():
            api=q['action'];chosen=signs.get(api,0)
            outcome={}
            roster=src.old.state(3)[0]
            for tag,direction in [('full',1),('blank',-1)]:
                names=roster if direction==1 else ([]if h=='A'else list(reversed(roster)))
                index=hx(src.old.message(queries[k],names,[]))
                assert r['routes'][k][tag]==index
                out=r['proposals'][index];name,details=grade.check(out,q)
                outcome[direction]=details['joint']
            if chosen:
                # For every query use both predictions and compare their outcomes in the order recovered from the logs.
                table.setdefault((h,api,k),[]).append((outcome[chosen],outcome[-chosen]))
            if v=='B':classes[h,api,k,seed]=sum(outcome.values())/2
        print('checked',m,seed,h,v,totals['inp'],flush=True)
    effects=read(p/'effects.csv')
    index={(x['part'],x['kind'],x['contrast']):float(x['estimate'])for x in effects
             if x['metric']=='joint'and x['draw']==x['assignment']=='mean'}
    targets={src.old.call(x)for x in teaching.values()}
    for part,h in itertools.product(('all','novel'),'AO'):
        values=collections.defaultdict(list)
        for (mode,api,k),pairs in table.items():
            if mode!=h:continue
            assert len(pairs)==6*len(d)
            if part=='novel'and(not truth[k]['args']or src.old.call(truth[k])in targets):continue
            views=[statistics.mean(y)for y in zip(*pairs)]
            base=statistics.mean(classes[h,api,k,j]for j in d)
            values[api].append([*views,base])
        per={api:[statistics.mean(x)for x in zip(*v)]for api,v in values.items()}
        assert len(per)==(36 if part=='all'else 24)
        n=sum(map(len,values.values()));assert n==(833 if part=='all'else 176)
        matched,conflict,control=[statistics.mean(y)for y in zip(*per.values())]
        for contrast,y in (('match',matched),('conflict',conflict),('B',control),('D',matched-conflict)):
            assert abs(y-index[part,h,contrast])<1e-12
        by_api=[u-v for u,v,z in per.values()]
        omitted=[statistics.mean(by_api[j]for j in range(len(per))if i!=j)for i in range(len(per))]
        results.append(dict(model=m,draws=d,view=h,part=part,n=n,apis=len(per),aligned=matched,opposite=conflict,uniform=control,
                difference=matched-conflict,up=sum(x>0 for x in by_api),low=min(omitted),high=max(omitted)))
    loc=OUT/m/d;loc.mkdir(parents=True,exist_ok=False)
    files={q:write(loc/(q+'.csv'),rows)for q,rows in [('costs',costs),('means',results)]}
    print('verified',put(loc/'checked.json',dict(model=m,draws=d,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),
          source=sha(f),files=files,schedule=schedules['all'])))
if __name__=='__main__':
    os.umask(0o077);audit(*sys.argv[1:])
