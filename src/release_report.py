"""Predefined validation and estimator comparison.  See note 89.

Variances and squared errors are in proportion units. Inputs to the benchmark
are read only after verification of the paid and validation receipts. The
census does not enter the certified or quota sampling decisions.
"""
import sys,math,time
from release import *
import stats_io as io
import panel_risk as pr
import batch_moments as bm
import switch_moments as sm
import batches
import fifty_risk as fr
import dense
import wili_report as wr


W=2
REPS=131072
CHECK=2048
METRICS=('sid','task','dataset','model','seed','branch','update')


def meta(r):
    return {k:r[k] for k in METRICS}


def read(name):
    return io.csv_rows(RESULT/(name+'.csv'))


def write(name,rows):
    io.write('release/'+name+'.csv',rows)


def observed(with_bits=False):
    valid=load(BASE/'valid.json')
    assert digest(COMMIT)==valid['commit']
    for f in ('cases','compute','intervals','cold'):
        assert digest(RESULT/(f+'.csv'))==valid[f]
    res=read('cases')
    assert len(res)==16
    if not with_bits:return res
    bits=restore(BASE/'full.npz',valid['full'])
    for i,r in enumerate(res):
        s,b=divmod(i,2)
        assert (s,b)==(int(r['sid']),int(r['branch']))
        E=bits[f'errors_{s}']
        assert E.shape==(4,N) and np.isin(E,[0,1]).all()
        n,m,c,ts,us,_=pr.from_record(r)
        y,a,d=E[[b,2,3]]
        np.testing.assert_array_equal(np.bincount(y+4*a+2*d,minlength=8),c)
        assert n==N and m==int(y.sum()) and 0<m<=n
    return res,bits


def oracle():
    """Numerically bound the best nonadaptive linear mask design per table."""
    import profile_oracle as opt
    records=[]
    for r in observed():
        table=pr.from_record(r)[2]
        result=opt.solve([table],opt.scores(3,'T'),[1,1,1])
        v,=result['panels']
        print(r['sid'],r['branch'],result['status'],result['gap'],100*math.sqrt(result['upper']))
        z=dict(**meta(r),W=W,lower=result['lower'],upper=result['upper'],relative=result['gap'],
               pp=100*math.sqrt(result['upper']),bound_pp=100*math.sqrt(result['lower']),
               status=result['status'],cost=v['spent'],T1=v['mse'][0],T2=v['mse'][1],
               **{f'mask_{j:03b}':int(x) for j,x in enumerate(v['design'],1)})
        assert z['cost']<=N
        records.append(z)
    write('oracle',records)


def evaluate(i,row,reps=REPS):
    n,m,counts,t,us,gram=pr.from_record(row)
    prior=pr.controls(row,[1,1,1],migration=True)
    seed=[SEED,2,i]
    cells=counts[[7,3,5,1]].tolist()
    draws=bm.summarize(n,cells,W,reps,seed)
    draws+=wr.earlier(np.random.default_rng([*seed,1]),n,m,t,W,reps)
    draws+=sm.rows(n,W,m,t,reps,[*seed,2])
    r=float(batches.rate(m/n,np.asarray(t)/m,n,W))
    s=min(n-W,max(1,int(n/(1+W*m/n*r))))
    v=(n-s)//W
    exact=[float(dense.screen(n,k,m,s,v)) for k in t]
    prior.append(dict(method='oracle_rate',T1=exact[0],T2=exact[1],screen=s,capacity=v,r=r))
    for d in prior:
        for side,k in enumerate(('T1','T2'),1):
            loss=d[k]
            extra={p:d[p] for p in ('cost','screen','capacity','r','accepted','verified','screened') if p in d}
            draws.append(dict(side=side,method=d['method'],mse=loss,pp=100*math.sqrt(max(0.,loss)),
                         se=0.,n=n,m=m,W=W,t=t[side-1],**extra))
    exact=fr.check(m,t,reps,[*seed,3])
    for v in exact:
        assert v['norm']<1.43
        draws.append(dict(**v,method='certified',W=W,se=0.))
    assert len(draws)==len(set((item['side'],item['method']) for item in draws))
    for v in draws:
        assert v['t']==t[v['side']-1] and v['n']==n and v['m']==m and v['W']==W
        assert 0<=v.get('cost',n)<=n+1.e-6
        v.setdefault('bias',0.);v.setdefault('bias_se',0.)
        if "seed" in v:v["simulation_seed"]=v.pop("seed")
    return [dict(**meta(row),**v) for v in draws]


def simulate(i,row,bits,reps=CHECK):
    """Use a literal row-level protocol. Check the exact paid run as well."""
    n,m,counts,t,us,gram=pr.from_record(row)
    sid,b=divmod(i,2)
    y,a,d=bits[f'errors_{sid}'][[b,2,3]]
    def do(rng):return pf.audit(lambda k:y[k],[lambda k:a[k],lambda k:d[k]],rng)
    first=do(np.random.default_rng([SEED,1,sid,b]))
    np.testing.assert_allclose(first.fraction,[float(row['t1']),float(row['t2'])],rtol=0,atol=1.e-13)
    for name in ('current','H','L','c','h','C','cost','rounds'):
        assert getattr(first,name)==int(row[name])
    assert first.verified==int(row['j'])
    seed=[SEED,3,i]
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(reps):
        ans=do(rng)
        assert 2<=ans.rounds<=4 and ans.cost<=N
        vals.append([*(ans.count-t),ans.cost,ans.rounds,ans.current,ans.verified,int(ans.H<=250)])
    diff=np.array(vals)
    records=[]
    for side,v in enumerate(diff.T[:2]/n,1):
        records.append(dict(**meta(row),side=side,m=m,t=t[side-1],rng=str(seed),reps=reps,
                     bias=v.mean(),bias_se=v.std(ddof=1)/math.sqrt(reps),mse=(v*v).mean(),
                     se=(v*v).std(ddof=1)/math.sqrt(reps),pp=100*np.sqrt((v*v).mean()),
                     cost=diff[:,2].mean(),maxcost=diff[:,2].max(),waves=diff[:,3].mean(),
                     screened=diff[:,4].mean(),verified=diff[:,5].mean(),sparse=diff[:,6].mean()))
    waves=wr.waves(np.random.default_rng([*seed,1]),m,W,65536,n)
    exact=pr.quotas(n,m,gram,W)
    for name,old,se in [('checked','verified','old_se'),('screened','screened','y_se')]:
        discrepancy=waves[name]-exact[old]
        waves[name+'_diff']=discrepancy
        assert abs(discrepancy)<7*waves[se]+1.e-6,(name,discrepancy,waves[se])
    return records,dict(**meta(row),m=m,reps=65536,**waves)


def worker(slot):
    data,bits=observed(True)
    a=[];b=[];c=[]
    for i in (2*slot,2*slot+1):
        tick=time.monotonic()
        a+=evaluate(i,data[i])
        vs,ws=simulate(i,data[i],bits)
        b+=vs;c.append(ws)
        print(i,len(a),ws,'elapsed',round(time.monotonic()-tick,3))
    for name,table in [('moments',a),('literal',b),('quota',c)]:
        write(f'{name}_{slot}',table)


def pool(results):
    """Every table receives the same weight and both predecessors reported."""
    out=[]
    for key,group in [('all',results)]+[(k,r) for name in ('update','model','dataset') for (k,),r in io.group(results,[name]).items()]:
        for (name,),part in io.group(group,['method']).items():
            halves=[[r for r in part if int(r['side'])==s] for s in (1,2)]
            size=len(halves[0])
            assert size==len(halves[1]) and size==len(set((r['sid'],r['branch']) for r in part))
            loss=[np.mean([float(r['mse']) for r in z]) for z in halves]
            worst=max(part,key=lambda r:r['normalized'])
            pp=[100*math.sqrt(z) for z in loss]
            out.append(dict(group=key,method=name,tables=size,side1=pp[0],side2=pp[1],
                      max_pp=max(pp),rms_pp=100*math.sqrt(np.mean(loss)),max_norm=worst['normalized'],
                      max_R=max(r['norm_R'] for r in part),max_raw=max(float(r['pp']) for r in part),
                      worst_sid=worst['sid'],worst_update=worst['update'],worst_side=worst['side']))
    return out


def report():
    data=observed()
    key=lambda r:(r['sid'],r['branch'])
    allrows={key(r):r for r in data}
    def combine(tag):
        rows=[r for s in range(8) for r in read(f'{tag}_{s}')]
        write(tag,rows)
        return rows
    rows=combine('moments')
    literal=combine('literal')
    waves=combine('quota')
    for r in read('oracle'):
        c=allrows[key(r)]
        for i in (1,2):
            loss=float(r['T'+str(i)])
            rows.append(dict(**meta(c),side=i,n=N,m=c['m'],t=c['T'+str(i)],method='oracle_linear',
                      mse=loss,se=0.,pp=100*math.sqrt(loss),cost=r['cost'],bias=0.,bias_se=0.,W=W))
    for r in rows:
        cost=float(r.get('cost') or 0)
        assert cost<=N+1.e-6
        c=allrows[key(r)]
        R=max(int(c[k]) for k in ('m','m1','m2'))
        assert str(r['m'])==c['m'] and str(r['t'])==c['T'+str(r['side'])]
        r.update(normalized=N**3*float(r['mse'])/(W*int(r['m'])**2),
                 norm_R=N**3*float(r['mse'])/(W*R**2))
    write('methods',rows)
    stats=pool(rows);write('summary',stats)
    lookup={(key(r),str(r['side'])):r for r in rows if r['method']=='certified'}
    assert len(lookup)==32 and len(literal)==32
    total=[]
    for v in literal:
        r=lookup[(key(v),v['side'])]
        z=lambda p,e:(float(v[p])-(float(r['mse']) if p=='mse' else 0.))/max(1.e-14,float(v[e]))
        total.append(dict(**v,law=r['mse'],bias_z=z('bias','bias_se'),mse_z=z('mse','se')))
    write('replay',total)
    print('replay max abs z',*[max(abs(r[x]) for r in total) for x in ['bias_z','mse_z']])
    measured=[];costs=[]
    for tag in ('paid','validation'):
        subset=[v for v in read('compute') if v['phase']==tag]
        for (sid,part),rs in io.group(subset,['sid','part']).items():
            counts={k:sum(int(v[k]) for v in rs) for k in ['n','slots','tokens','padded','shared','shared_grade',
                     'shared_flips','ties','control','control_padded','flips','grades']}
            secs={k:sum(float(v[k]) for v in rs) for k in ['seconds','wall','setup','switch','control_s']}
            if tag=='paid':
                r=allrows[(sid,part)]
                assert int(r['cost'])==counts['n']<=N and int(r['rounds'])==max(int(v['wave']) for v in rs)
            costs.append(dict(phase=tag,**identifiers(int(sid)),part=part,device=rs[0]['device'],
                     **counts,**secs,occupancy=counts['n']/counts['slots'],efficiency=counts['tokens']/counts['padded']))
    write('cost',costs)
    assert len(costs)==32 and not any(r[k] for k in ('grades','shared_grade') for r in costs)
    for tag in ('paid','validation'):
        subset=[v for v in costs if v['phase']==tag]
        print(tag,'calls, controls, shared, seconds',*[sum(v[k] for v in subset) for k in ('n','control','shared','seconds')])
    ci=read('intervals')
    for (level,),rs in io.group(ci,['level']).items():
        assert len(rs)==32
        print(level,sum(int(r['covered']) for r in rs),np.mean([float(r['width']) for r in rs])*100)
    previous=io.csv_rows(io.RES/'increment/cases.csv')
    old={(r['sid'],r['branch']):r for r in previous if r['mode']=='all'}
    for rec in data:
        orig=old[rec['sid'],rec['update']]
        assert rec['dataset']==orig['old'] and rec['model']==orig['model'] and rec['seed']==orig['seed']
        for i in ('1','2'):
            x=int(rec['m'+i]);y=int(rec['m'])
            t=int(rec['T'+i]);u=int(rec['U'+i]);est=float(rec['t'+i])
            assert t-u==y-x
            law=lookup[key(rec),i]
            measured.append(dict(**meta(rec),side=i,pilot=rec['H'],sparse=rec['sparse'],waves=rec['rounds'],
                         paid=rec['cost'],older=x/N,current=y/N,new=t/N,recovered=u/N,increase=(y-x)/N,
                         estimate=est,error_pp=100*(est-t/N),rmse_pp=law['pp'],norm=law['normalized'],
                         previous_first_task_accuracy=orig['y_acc'],previous_second_task_accuracy=orig['new_acc']))
    write('performance',measured)
    primary={v['method']:v for v in stats if v['group']=='all'}
    for method in ['certified','quota','uniform','reserve','oracle_linear','oracle_screen','two','three','four','switch']:
        print(primary[method])
    rehearsal=[r for r in data if r['branch']=='1']
    targets=[r for r in rehearsal if r['task']=='0']
    remainder=[r for r in data if r not in targets]
    predictions=[]
    def pred(test,value,threshold,check):
        predictions.append(dict(test=test,value=value,threshold=threshold,passed=int(check)))
    ratio=math.sqrt(primary['certified']['max_norm']/primary['uniform']['max_norm'])
    pred('sqrt(max normalized risk) certified / uniform',ratio,'<0.35',ratio<.35)
    ratio=primary['quota']['max_pp']/primary['certified']['max_pp']
    pred('pooled marginal RMSE quota / certified',ratio,'<=0.97',ratio<=.97)
    a=sum(int(r['sparse']) for r in targets)
    pred('DBpedia rehearsal H<=250',a,'>=3 of 4',a>=3)
    a=sum(int(r['sparse']) for r in remainder)
    pred('all other H<=250',a,'0 of 12',a==0)
    a=sum(int(r['U2'])>0 for r in rehearsal)
    pred('rehearsal recoveries against old-task checkpoint',a,'8 of 8',a==8)
    write('forecast',predictions)
    print('forecast',predictions)
    print('quota waves',np.mean([float(x['waves']) for x in waves]))
    tested=max(abs(v[k]) for v in total for k in ('bias_z','mse_z'))
    assert tested<7.,tested


if __name__=='__main__':
    name=sys.argv[1]
    if name=='oracle':oracle()
    elif name=='report':report()
    else:worker(int(name))
