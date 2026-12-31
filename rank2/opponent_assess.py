"""Unmask WMT22 only after the history and withheld-column decisions are fixed."""
from fractions import Fraction as Q
import json
import numpy as np
from rank2 import opponent as op

def column(table,proof,p,lock,common):
    assert table==p.disclose(table['indices'])
    intervals=op.reader.verify(table,proof)
    decisions=op.reader.decisions(table,proof)
    chosen=decisions['chosen']
    assert [v['choice'] for v in chosen]==lock['picks']
    for name in ('linear','log'):
        assert decisions[name]['choices']==lock[name]
    caps=[]
    for j,seq in enumerate(intervals):
        for k,(l,h) in enumerate(seq,1):
            assert l<=p.exact[j][k]<=h
    for k in range(p.t-1):
        caps.append(max(intervals[i][k][1]-intervals[i][k][0]+
                        intervals[j][k][1]-intervals[j][k][0] for i in range(len(intervals)) for j in range(i)))
    bounds=[Q(row['worst']) for row in chosen]
    covered=[q<=Q(1,1000) for q in bounds]
    hidden=[i for i in range(p.t-1) if i+2 not in table['indices']]
    def loss(act,check=False):
        loss=[]
        for k,j in enumerate(act):
            z=max(x[k+1] for x in p.exact)-p.exact[j][k+1]
            if check:assert z<=bounds[k]
            loss.append(z)
        def sizes(q):
            if not q:return None
            return dict(n=len(q),hits=q.count(Q(0)),max=float(max(q)),mean=float(sum(q)/len(q)),
                        material=sum(a>=Q(1,100) for a in q))
        return {**sizes(loss),'by_k':list(map(float,loss)),'omitted':sizes([loss[k] for k in hidden]),
                'common':sizes([loss[k-2] for k in common])}
    return dict(count=sum(covered),max_bound=float(max(bounds)),mean_bound=float(sum(bounds)/len(bounds)),
                omitted_certified=sum(covered[k] for k in hidden),omitted_n=len(hidden),
                bounds=list(map(float,bounds)),max_pair_width=list(map(float,caps)),
                strict=sum(q['strict'] for q in chosen),picks=loss(lock['picks'],True),
                linear=loss(lock['linear']),log=loss(lock['log']),
                two=loss([decisions['two']]*(p.t-1)),
                unanimous=[dict(index=i,loss=loss([i]*(p.t-1))) for i in decisions['common']])

def fixed(p,h,common):
    full=p.u[:,:,-1]
    vals={}
    for name,j in h['picks'].items():
        loss=np.max(p.mean[:,1:],0)-p.mean[j,1:]
        vals[name]=dict(value=float(p.mean[j,-1]),regret=float(loss[-1]),
                   curve_loss=loss.tolist(),common_mean=float(loss[np.array(common)-2].mean()) if common else None,
                   human=float(p.money[:,j].mean()))
    for key,v in [('history_system',np.eye(p.t)[h['system']]),('lexical',np.eye(p.t)[0]),
                  ('random',np.full(p.t,1/p.t)),('plurality',p.plural)]:
        vals[key]=dict(value=float((p.y*v).sum(1).mean()),human=float((p.h*v).sum(1).mean()))
    i,j=h['picks']['full'],h['picks']['auc']
    disagreement=float((full[:,i]+full[:,j]-2*full[:,i]*full[:,j]).mean()) if i!=j else 0.
    fields=[]
    for z in h['fields']:
        c,d=z['full'],z['auc']
        top=max(p.mean[q,-1] for q in z['field'])
        fields.append(dict(**z,gain=float(p.mean[c,-1]-p.mean[d,-1]),
                 disagreement=float((full[:,c]+full[:,d]-2*full[:,c]*full[:,d]).mean()) if c!=d else 0.,
                 ceiling=float(top-p.mean[d,-1])))
    return dict(choices=vals,disagreement=disagreement,fields=fields,oracle=float(p.mean[:,-1].max()),
                leader=p.best(list(range(len(op.NAMES)))),pair_leader=p.pair(list(range(len(op.NAMES)))))

def groups(panels,history,draws,seed):
    gs=sorted(set(g for p in panels.values() for g in p.groups))
    n=len(gs)
    rng=np.random.default_rng(seed)
    # Same component indices for all directions, including the English pairs.
    idx=rng.integers(0,n,(draws,n))
    count=np.zeros((draws,n),float)
    np.add.at(count,(np.arange(draws)[:,None],idx),1)
    band=np.zeros(draws)
    pooled=np.zeros((draws,3))
    raw=[];restrict=[];directions={}
    quant=lambda v:np.quantile(v,[.025,.975],axis=0).T.tolist()
    for lp,p in panels.items():
        diff=p.contrast(history['directions'][lp])
        ids=np.searchsorted(gs,p.groups)
        sums=np.zeros((n,diff.shape[1]));np.add.at(sums,ids,diff)
        scales=np.bincount(ids,minlength=n)
        den=count@scales
        assert den.min()>0
        res=count@sums/den[:,None]
        pooled+=res/len(panels)
        raw.append(diff.mean(0))
        assert (~p.convo).any()
        restrict.append(diff[~p.convo].mean(0))
        cur=p.u[:,:,1:]
        x=np.zeros((n,*cur.shape[1:]))
        np.add.at(x,ids,cur-p.mean[None,:,1:])
        dist=(count@x.reshape(n,-1)).reshape(-1,*x.shape[1:])/den[:,None,None]
        high=np.ptp(dist,axis=1).max(1)
        band=np.maximum(band,high)
        directions[lp]=dict(gain=raw[-1].tolist(),interval=quant(res),no_conversation=restrict[-1].tolist(),
                            band=float(np.quantile(high,.95)))
    means=np.mean(raw,0)
    ci=quant(pooled)
    return dict(gain=float(means[0]),interval=ci[0],passed=bool(means[0]>=.01 and ci[0][0]>0),
               groups=n,all_means=means.tolist(),all_intervals=ci,
               unif95=float(np.quantile(band,.95)),directions=directions,
               no_conversation=np.mean(restrict,0).tolist())

def assess(panels,history,reports,base,draws=op.DRAWS,seed=op.SEED):
    primary=groups(panels,history,draws,seed)
    if draws==op.DRAWS:assert primary['groups']==195
    rows={}
    for lp,p in panels.items():
        tests=reports['directions'][lp]
        hist=history['directions'][lp]
        common=sorted(set(range(2,p.t+1))-set().union(*(set(hist['columns'][j]) for j in op.RULES if j!='pair')))
        cols={}
        for tag in op.RULES:
            r=tests[tag]
            path=base/f'{lp}_{tag}.json'
            assert op.e.sha(path)==r['proof'] and r['table']['indices']==hist['columns'][tag]
            cols[tag]=column(r['table'],json.loads(path.read_bytes()),p,r,common)
            cols[tag]['prompt_dominates']=sum(2*primary['unif95']>v for v in cols[tag]['max_pair_width'])
        rows[lp]=dict(stats=p.shape(),curve=p.mean.tolist(),auc=p.auc.mean(0).tolist(),common=common,
                      fixed=fixed(p,hist,common),columns=cols)
    summary={}
    for tag in op.RULES:
        a=[v['columns'][tag] for v in rows.values()]
        summary[tag]=dict(count=sum(r['count'] for r in a),max_bound=max(r['max_bound'] for r in a),
           max_loss=max(r['picks']['max'] for r in a),max_linear=max(r['linear']['max'] for r in a),
           max_log=max(r['log']['max'] for r in a),strict=sum(r['strict'] for r in a),
           n=sum(p.t-1 for p in panels.values()))
    x,y=summary['design'],summary['powers']
    worst=min(v['columns']['design']['count']-v['columns']['powers']['count'] for v in rows.values())
    passed=x['count']>y['count'] and x['max_bound']<y['max_bound'] and worst>=-1
    return dict(primary=primary,directions=rows,certified=summary,report_passed=passed,worst_count_delta=worst)
