"""Reconcile two independent primary analyses, using aggregate files only."""
from pathlib import Path
import hashlib,json
from math import isfinite, isclose

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'rank2/evidence'
NAMES={'H':'History','P':'Pair','O':'PairOffset','F':'Full'}
EFFECTS={'P-shuffle':'target','H-shuffle':'mix_cost','H-P':'H-P','O-P':'O-P','O-H':'O-H','F-P':'F-P'}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text())
def variants(d):
    for key,val in d['panels'].items():yield key,val
    for key in ('sources','mist_tasks'):
        for k,r in d[key].items():yield k,r
    yield 'main', d['overall']
def run():
    inputs={k:DIR/f'identity_{k}.json' for k in ['assess','audit','verified']}
    a,b,v=map(load,inputs.values())
    assert a['proof']==digest(inputs['verified'])
    assert a['seed']==b['seed']==2026123161 and a['draws']==b['draws']==16384
    assert a['success']==b['overall']['joint_positive'] and b['assessment_groups']==v['counts'][1]
    assert set(a['panels'])==set(b['panels'])==set(v['panels']) and len(a['panels'])==30
    assert b['locks']==v['meta']['locks']
    for f,h in {**a['code'],**b['implementation']}.items():assert h==digest(ROOT/'rank2'/f)
    locks={}
    for src,h in b['locks'].items():
        p=ROOT/'prereg'/f'rank2_identity_{src}.json'
        assert digest(p)==h
        locks.update(load(p)['panels'])
    count=0;errors={};ci=[];checked=set()
    def same(x,y,stat):
        nonlocal count
        assert isfinite(x) and isfinite(y)
        delta=abs(x-y)
        assert delta<1e-8,(key,stat,x,y)
        errors[stat]=max(errors.get(stat,0),delta)
        count+=1
    def check_interval(r,s,stat):
        # Independent auditor uses outward order indices, while the original
        # two-sided presentation uses linear interpolation. Primary decisions
        # use *exactly* the same order indices and are checked separately below.
        assert s[0]-1e-8<=r[0]<=r[1]<=s[1]+1e-8,(key,stat,r,s)
        ci.extend([abs(x-y) for x,y in zip(r,s)])
    for key,z in variants(b):
        assert key not in checked
        checked.add(key)
        aggregate=key in a['summary']
        q=a['summary'][key] if aggregate else a['panels'][key]
        e=q['effects'];u=z['point'];low=z['two_sided95']
        if aggregate:
            raw=q['history_vs_best']
            same(raw['estimate'],u['H-best'],'H-best')
            for alpha,tail in [('0.05','lo05'),('0.01','lo01')]:
                same(raw[alpha]['lower'],z[tail]['H-best'],'H-best '+tail)
                assert raw[alpha]['gap']>=-1e-8
            for act,n in NAMES.items():
                r=q['scores'][n]
                same(r['estimate'],u[act],act)
                check_interval(r['ci'],low[act],act)
            for kind,m in q['predictions'].items():
                for col,t in enumerate(['H-P','O-P']):
                    r=[(v,locks[k]['forecast']['gaps'][kind][col],b['panels'][k]['point'][t]) for k,v in q['weights'].items()]
                    for name,val in [('absolute',sum(w*abs(x-y) for w,x,y in r)),
                                     ('mean',sum(w*x for w,x,y in r)),
                                     ('bias',sum(w*(x-y) for w,x,y in r)),
                                     ('regret',sum(w*(max(y,0)-(y if x>0 else 0)) for w,x,y in r)),
                                     ('active',sum(abs(y)>1e-9 for w,x,y in r)),
                                     ('correct',sum(abs(y)>1e-9 and x*y>0 for w,x,y in r))]:
                        same(m[name][col],val,'forecast '+name)
        else:
            for act,n in NAMES.items():
                idx=q['rules'].index(n)
                same(q['widths']['grade'][idx][-1],u[act],act)
                check_interval([row[a['policies'].index(n)] for row in q['policy_ci']],low[act],act)
                shares=q['shares'][idx]
                same(sum(shares),1.,'share normalization')
                change,win,loss,gain,cost=q['counts'][idx]
                assert -1e-9<=win+loss<=change+1e-8<=1+2e-8
                same(gain-cost,u[act]-u['H'],'benefit minus harm')
            same(min(q['history_vs_raw']),u['H-best'],'H-best')
            same(q['widths']['mix'][q['rules'].index('Pair')][-1],u['shuffle'],'shuffle')
            for kind,gaps in locks[key]['forecast']['gaps'].items():
                for forecast,err,contrast in zip(gaps,q['forecast_error'][kind],['H-P','O-P']):
                    same(err,forecast-u[contrast],'forecast error')
        same(e['H-P']['estimate']+e['target']['estimate'],u['H-shuffle'],'decomposition')
        same(e['CV-P']['estimate']-e['CV-H']['estimate'],u['H-P'],'CV decomposition')
        for stat,field in EFFECTS.items():
            r=e[field]
            same(r['estimate'],u[stat],stat)
            check_interval(r['ci'],low[stat],stat)
            for tail in ('05','01'):
                if stat in z['lo'+tail]:
                    same(r['low'+tail],z['lo'+tail][stat],stat+' lo'+tail)
    assert len(checked)==36
    return dict(checks=count,max_abs_error=max(errors.values()),errors=errors,
        two_sided_endpoints=len(ci),max_outward_delta=max(ci),verified=len(checked),
        proof={k:digest(p) for k,p in inputs.items()},
        near_zero_sign_disagreements=b['near_zero_forecast_sign_discrepancies'],
        same_decision=True,primary_success=a['success'])
if __name__=='__main__':
    z=run()
    (DIR/'identity_agree.json').write_text(json.dumps(z,sort_keys=True,indent=2)+'\n')
    print({k:v for k,v in z.items() if not isinstance(v,dict)})
