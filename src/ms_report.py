"""Evaluate the preregistered comparisons of notes 97 and 98 after validation.

Uniform, quota, self-calibrating and other risks use the earlier modules.
The new estimator integrates its conditional count law directly. A separate
literal callback replay checks all primary risks. No deployment decisions
or estimates are recomputed using withheld outcomes.
"""
from ms import *
import stats_io as io
import panel_risk as pr
import release_report as rr
import insertion_risk as ir
from insert_decision import chosen
import wili_report as wr
import math,sys,time

COUNT=len(STREAMS)*2
W=2
REPS=2048
BLOCKS=7


def read(tag):return io.csv_rows(RESULT/(tag+'.csv'))
def write(tag,rows):io.write('multilingual/'+tag+'.csv',rows)


def verified(full=False):
    info=load(BASE/'valid.json')
    assert digest(COMMIT)==info['commit']
    for name in ('cases','intervals','compute','locales'):
        assert digest(RESULT/(name+'.csv'))==info[name]
    rows=read('cases')
    assert len(rows)==COUNT
    for i,r in enumerate(rows):
        assert i==2*int(r['sid'])+int(r['branch'])
        assert r['update']==SNAPS[i%2] and int(r['cost'])<=N
        assert tuple(STREAMS[i//2])==(int(r['task']),r['model'],int(r['seed']))
        pr.from_record(r)
    if not full:return rows
    with np.load(BASE/'full.npz',allow_pickle=False) as z:
        assert digest(BASE/'full.npz')==info['full']
        bits=[z[f'errors_{i}'][:,:N].astype(bool) for i in range(COUNT//2)]
    return rows,bits


def oracle():
    import profile_oracle as opt
    out=[]
    for row in verified():
        table=pr.from_record(row)[2]
        result=opt.solve([table],opt.scores(3,'T'),[1,1,1])
        v,=result['panels']
        z=dict(**rr.meta(row),W=W,lower=result['lower'],upper=result['upper'],relative=result['gap'],
               pp=100*math.sqrt(result['upper']),bound_pp=100*math.sqrt(result['lower']),
               status=result['status'],cost=v['spent'],T1=v['mse'][0],T2=v['mse'][1],
               **{f'mask_{j:03b}':int(x) for j,x in enumerate(v['design'],1)})
        assert z['cost']<=N
        print(z['sid'],z['branch'],z['relative'],z['pp'])
        out.append(z)
    write('oracle',out)


def simulate(i,row,bits,reps=REPS):
    """Check the complete application callback on independent permutations."""
    sid,branch=divmod(i,2)
    x1,x2=bits[2:];y=bits[branch]
    n,m,_,ts,_,g=pr.from_record(row)
    assert (int((y&~x1).sum()),int((y&~x2).sum()))==ts
    def do(rng):
        return design.audit(lambda j:y[j],[lambda j:x1[j],lambda j:x2[j]],rng)
    blind=do(np.random.default_rng([SEED,1,sid,branch]))
    for k in ('rounds','cost','H','L','c','h','C','j'):
        assert getattr(blind,k)==int(row[k]),k
    np.testing.assert_array_equal(blind.fractions,[float(row[k]) for k in ('t1','t2')])
    rng=np.random.default_rng([SEED,5,i])
    vals=[]
    for _ in range(reps):
        r=do(rng)
        assert r.cost<=n and r.rounds<=4
        vals.append([*(r.fractions-np.array(ts)/n),r.cost,r.rounds,n-r.h,r.j])
    delta=np.array(vals)
    records=[]
    for side,v in enumerate(delta.T[:2],1):
        records.append(dict(**rr.meta(row),side=side,m=m,t=ts[side-1],reps=reps,
           bias=v.mean(),bias_se=v.std(ddof=1)/math.sqrt(reps),mse=(v*v).mean(),
           se=(v*v).std(ddof=1)/math.sqrt(reps),pp=100*np.sqrt((v*v).mean()),
           cost=delta[:,2].mean(),maxcost=delta[:,2].max(),waves=delta[:,3].mean(),
           screened=delta[:,4].mean(),verified=delta[:,5].mean()))
    waves=wr.waves(np.random.default_rng([SEED,5,i,2]),m,W,65536,n)
    exact=pr.quotas(n,m,g,W)
    for name,old,se in [('checked','verified','old_se'),('screened','screened','y_se')]:
        discrepancy=waves[name]-exact[old]
        waves[name+'_diff']=discrepancy
        assert abs(discrepancy)<7*waves[se]+1.e-6,(name,discrepancy,waves[se])
    return records,dict(**rr.meta(row),m=m,reps=65536,**waves)


def evaluate(i,r):
    n,m,_,ts,_,_=pr.from_record(r)
    # Existing controls including note 88. Their Monte Carlo seeds do not
    # repeat any earlier task. Analytical controls do not depend on i.
    vals=rr.evaluate(1000+i,r)
    for v in ir.data(chosen,n,m,ts):
        assert v['method'] in ir.METHODS and v['cost']<=n+1.e-7
        if v['method']=='insertion':
            assert v['worst']<1.000043 and abs(v['bias_m'])<5.e-9
        vals.append(dict(**rr.meta(r),**v,se=0.,bias_se=0.))
    assert len(vals)==len(set((v['side'],v['method']) for v in vals))
    return vals


def worker(slot):
    rows,bits=verified(True)
    records=[];calls=[];waves=[]
    for i in range(slot,COUNT,BLOCKS):
        t=time.perf_counter()
        records+=evaluate(i,rows[i])
        d,q=simulate(i,rows[i],bits[i//2])
        calls.extend(d);waves.append(q)
        print('task',i,len(records),'elapsed',time.perf_counter()-t)
    for tag,data in [('moments',records),('literal',calls),('quota',waves)]:write(f'{tag}_{slot}',data)


def pool(rows):
    out=[]
    parts=[('all',rows)]
    for fields in (('model',),('dataset',),('update',),('model','dataset'),('dataset','update')):
        for key,z in io.group(rows,list(fields)).items():
            parts.append(('_'.join(key),z))
    for tag,part in parts:
        for (name,),group in io.group(part,['method']).items():
            halves=[[r for r in group if int(r['side'])==s] for s in (1,2)]
            size=len(halves[0])
            assert size==len(halves[1]) and size==len(set((r['sid'],r['branch']) for r in group))
            loss=np.array([np.mean([float(r['mse']) for r in z]) for z in halves])
            worst=max(group,key=lambda r:r['normalized'])
            pp=100*np.sqrt(loss)
            out.append(dict(group=tag,method=name,tables=size,side1=pp[0],side2=pp[1],max_pp=max(pp),
               rms_pp=100*np.sqrt(np.mean(loss)),max_norm=worst['normalized'],max_R=max(r['norm_R'] for r in group),
               max_raw=max(float(r['pp']) for r in group),worst_sid=worst['sid'],worst_update=worst['update'],
               worst_side=worst['side']))
    return out


def report():
    cases=verified()
    key=lambda r:(r['sid'],r['branch'])
    table={key(r):r for r in cases}
    def combine(tag):
        rows=[r for i in range(BLOCKS) for r in read(f'{tag}_{i}')]
        write(tag,rows)
        return rows
    rows=combine('moments');literal=combine('literal')
    waves=combine('quota')
    for r in read('oracle'):
        c=table[key(r)]
        for i in (1,2):
            loss=float(r['T'+str(i)])
            rows.append(dict(**rr.meta(c),side=i,n=N,m=c['m'],t=c['T'+str(i)],method='oracle_linear',
                      mse=loss,se=0.,pp=100*math.sqrt(loss),cost=r['cost'],bias=0.,bias_se=0.,W=W))
    for r in rows:
        c=table[key(r)]
        assert float(r.get('cost') or 0)<=N+1.e-6
        R=max(int(c[k]) for k in ('m','m1','m2'))
        assert str(r['m'])==c['m'] and str(r['t'])==c['T'+str(r['side'])]
        r.update(normalized=N**3*float(r['mse'])/(W*max(1,int(r['m']))**2),
                 norm_R=N**3*float(r['mse'])/(W*max(R,1)**2))
    write('methods',rows)
    pooled=pool(rows);write('summary',pooled)
    by={(s['group'],s['method']):s for s in pooled}
    lookup={(key(r),str(r['side'])):r for r in rows if r['method']=='insertion'}
    assert len(lookup)==len(literal)==COUNT*2
    checks=[]
    for v in literal:
        r=lookup[(key(v),v['side'])]
        z=lambda p,e:(float(v[p])-(float(r['mse']) if p=='mse' else 0.))/max(1.e-14,float(v[e]))
        checks.append(dict(**v,law=r['mse'],bias_z=z('bias','bias_se'),mse_z=z('mse','se')))
    write('replay',checks)
    print('max replay z',*[max(abs(r[x]) for r in checks) for x in ['bias_z','mse_z']])
    results=[]
    for group in ('all','language','scenario',*(m+'_'+s for m in MODELS for s in SETS)):
        a=by[group,'insertion'];b=by[group,'quota'];u=by[group,'uniform']
        item=dict(group=group,new=a['max_pp'],quota=b['max_pp'],uniform=u['max_pp'],
                  ratio=a['max_pp']/b['max_pp'],versus=a['max_pp']/u['max_pp'],
                  new_norm=a['max_norm'],quota_norm=b['max_norm'],uniform_norm=u['max_norm'],
                  primary=int(group not in ['all','language','scenario']),within_five=int(a['max_pp']<=1.05*b['max_pp']),
                  wins_uniform=int(a['max_pp']<u['max_pp']))
        print(item);results.append(item)
    write('forecast',results)
    print('primary met',all(d['within_five'] for d in results if d['primary']),
          'LID',results[1]['wins_uniform'],'stable_break',sum(int(r['stable_break']) for r in cases))
    ci=[]
    for (level,),group in io.group(read('intervals'),['level']).items():
        k=lambda r:(key(r),r['side'])
        a={k(r):r for r in group if r['method']=='stopped'}
        b={k(r):r for r in group if r['method']=='prefix'}
        assert a.keys()==b.keys() and len(a)==2*COUNT
        w=lambda z:int(z['hi'])-int(z['lo'])
        gap=[w(b[v])-w(a[v]) for v in a]
        for tag,d in [('stopped',a),('prefix',b)]:
            item=dict(level=level,method=tag,targets=len(d),covered=sum(int(v['covered']) for v in d.values()),
                      m_covered=sum(int(v['m_covered']) for v in d.values()),median_width=np.median([w(v) for v in d.values()]),
                      diff=np.median(gap),wins=sum(x>0 for x in gap),ties=sum(x==0 for x in gap))
            print(item);ci.append(item)
    write('coverage',ci)
    costs=[]
    for (stage,),part in io.group(read('compute'),['phase']).items():
        fields=('n','tokens','slots','padded','shared','shared_grade','shared_flips','control','control_padded',
                'ties','flips','grades','audit','utility')
        vals={v:sum(int(r[v]) for r in part) for v in fields}
        times={v:sum(float(r[v]) for r in part) for v in ('setup','wall','switch','control_s','seconds')}
        print(stage,vals);costs.append(dict(phase=stage,**vals,**times))
    write('cost',costs)
    print('quota mean waves',np.mean([float(v['waves']) for v in waves]))


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='oracle':oracle()
    elif cmd=='report':report()
    else:worker(int(cmd))
