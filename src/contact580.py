"""Decompose paired differences by first command disagreement, without attributing causation."""
import sqlite3,os,sys,time,collections,statistics,json
import trend564 as trend
from trend564 import ROOT,Path,sha,hx,load,put,DS,panel,write,sheet
DOC=ROOT/'notes/580_pre.md'
OUT=ROOT/'results/program/580'
def get(view,label,stamp):
    start=label=='start'
    mode='--D'if start else label+label+'D'
    seq='000'if start else stamp
    view.read(label,mode,seq,not start,baseline=start)
    loc=panel.OUT/view.model/('bank1'if start else'bank'+view.draw)/('I'if start else view.order)/mode/seq
    z=load(loc/'graded.json');a=panel.NS(**z['config'])
    path=panel.loc(a,z['job']);summary=load(path/'complete.json')
    assert sha(path/'games.jsonl')==summary['file']
    tables=collections.defaultdict(dict)
    with (path/'games.jsonl').open()as f:
        for line in f:
            d,p,x=json.loads(line);k=x['case'];key=(d,int(p[0]))
            assert p==p[0]*3 and k not in tables[key]
            tables[key][k]=x
    for (d,i),rows in tables.items():
        name=label if start else label+str(i)*3
        evidence=view.tables[name][d]
        assert [z['case']for z in evidence]==list(rows)==trend.axis(d)
        for z,x in zip(evidence,rows.values()):
            assert int(z['win'])==x['win']and float(z['reward'])==x['score']
            assert int(z['steps'])==len(x['path'])
            assert int(z['calls'])==sum(r['reader']is not None for r in x['path'])
            assert int(z['case_actions'])==sum(r['access']['fired']for r in x['path'])
    return tables
def where(x):
    if x['reader']is not None:return 'W'
    assert x['rule']is not None
    return 'M'if x['access']['fired']else'H'
def split(x,y):
    assert all(x[k]==y[k]for k in ('mission','first','case'))
    change=False
    for j,(a,b)in enumerate(zip(x['path'],y['path'])):
        assert a['before']==b['before']
        if a['reader']is not None and b['reader']is not None:
            assert a['reader']['digest']==b['reader']['digest']
        f,g=where(a),where(b)
        if a['cmd']!=b['cmd']:
            return f+g,j,int(change)
        assert a['after']==b['after']
        change|=f!=g
    assert len(x['path'])==len(y['path'])and all(x[k]==y[k]for k in ('win','score','end'))
    return 'same',len(x['path']),int(change)
def origin(x):
    roles=[where(a)for a in x['path']]
    return dict(no_calls=int('W'not in roles),no_episodes=int('M'not in roles),entirely_memory=int(set(roles)=={'M'}),
             always_model=int(set(roles)=={'W'}),distinct=len(set(roles)),calls=roles.count('W'),win=x['win'],
             win_no_calls=x['win']*int('W'not in roles))
def combine(by,keys,stage):
    out=[]
    for values,z in sorted(by.items()):
        a=dict(zip(keys,values));a.update(stage=stage)
        a.update(n=len(z))
        for t in z[0]:a[t]=sum(x[t]for x in z)
        out.append(a)
    return out
def run(m,draw,order,arms):
    tic=time.monotonic()
    assert arms in ('UG','UGEN')
    loc=trend.OUT/m/('bank'+draw)/order/arms
    veri=load(loc/'verified.json')
    prior=sheet(loc/'effects.csv');assert sha(loc/'effects.csv')==veri['files']['effects']
    assert sha(loc/'summary.csv')==veri['files']['summary']
    means={(x['stage'],x['domain'],x['arm']):float(x['win'])for x in sheet(loc/'summary.csv')}
    view=trend.View(m,draw,order)
    before=get(view,'start','000')
    pairs=[('G','U')]+([('G','E'),('U','N')]if 'E'in arms else[])+[(v,'start')for v in arms]
    summary=[];byrole=[];use=[];history=collections.defaultdict(list)
    for stamps in ('111222333','444555666'):
        games={v:get(view,v,stamps)for v in arms}
        for i in map(int,stamps[::3]):
            counts=collections.defaultdict(list);roles=collections.defaultdict(list);places=collections.defaultdict(list)
            for d in DS:
                arr={v:games[v][d,i]for v in arms};arr['start']=before[d,0]
                for k in trend.axis(d):
                    state={v:origin(x[k])for v,x in arr.items()}
                    for v,z in state.items():places[d,v].append(z)
                    for a,b in pairs:
                        tag=a+'-'+b
                        x=arr[a][k];y=arr[b][k]
                        key,step,earlier=split(x,y)
                        delta=x['win']-y['win']
                        rec=dict(changed=int(key!='same'),handoff=earlier,gain=int(delta>0),loss=int(delta<0),
                                net=delta,reward=x['score']-y['score'],steps=len(x['path'])-len(y['path']),
                                calls=state[a]['calls']-state[b]['calls'],prefix=step,
                                neither_calls=state[a]['no_calls']*state[b]['no_calls'])
                        assert not delta or key!='same'
                        counts[d,tag].append(rec);roles[d,tag,key].append(rec)
                        history[d,k,tag].append(delta)
            summary.extend(combine(counts,('domain','pair'),i))
            byrole.extend(combine(roles,('domain','pair','source'),i))
            use.extend(combine(places,('domain','arm'),i))
            print('checked',i,round(time.monotonic()-tic,1),flush=True)
    assert all(veri['results'][k]==v for k,v in view.certs.items())
    for d in DS:
        for a,b in pairs:
            c=a+'-'+b
            for t in (1,2,3,4,5,6,'mean'):
                ref=[v for v in prior if v['domain']==d and v['stage']==str(t)and v['contrast']==c and v['metric']=='win']
                assert len(ref)==int(c not in ('N-start','E-start'))
                r=statistics.mean(x['net']/x['n']for x in summary if x['pair']==c and x['domain']==d and t in ('mean',x['stage']))
                assert abs(r-means[str(t),d,a]+means[str(t),d,b])<1e-12
                if ref:assert abs(r-float(ref[0]['estimate']))<1e-12
    lives=[]
    for (d,k,c),ys in history.items():
        assert len(ys)==6
        first=next((j+1 for j,x in enumerate(ys)if x),0)
        lives.append(dict(domain=d,case=k,pair=c,first=first,wins=ys.count(1),losses=ys.count(-1),net=sum(ys),end=ys[-1],
                     reversed=int(1 in ys and -1 in ys),vanished=int(first>0 and ys[-1]==0),series=''.join('0+-'[x]for x in ys)))
    out=OUT/m/('bank'+draw)/order/arms;out.mkdir(exist_ok=False,parents=True)
    files={k:write(out/(k+'.csv'),v)for k,v in dict(summary=summary,origin=byrole,usage=use,lifetime=lives).items()}
    print('done',put(out/'audit.json',dict(files=files,job=os.environ['SLURM_JOB_ID'],previous=sha(loc/'verified.json'),
          pins={f.name:sha(f)for f in (DOC,Path(__file__),Path(trend.__file__))})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
