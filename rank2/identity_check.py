"""Check secondary evidence against frozen primary values."""
from rank2.identity_agree import ROOT,DIR,load,digest,run
import json
from math import isfinite

def check():
    assert run()==load(DIR/'identity_agree.json')
    a=load(DIR/'identity_assess.json')
    files={f:DIR/f'identity_{f}.json' for f in ('budget','controls','format','mist','screens','refit')}
    c={k:load(p) for k,p in files.items()}
    labels=('History','Pair','PairOffset','Full')
    err=[]
    def same(u,v):
        if isinstance(u,list):
            assert len(u)==len(v)
            for x,y in zip(u,v):same(x,y)
            return
        assert isfinite(u) and isfinite(v) and abs(u-v)<1e-8,(k,u,v)
        err.append(abs(u-v))
    def marks(q,field):
        for label,x in q.items():
            point=x[field];lo,hi=x['ci']
            assert isfinite(point) and isfinite(lo) and isfinite(hi) and lo<=hi
        for name,i,j in [('H-P',0,1),('O-P',2,1),('O-H',2,0),('F-P',3,1)]:
            same(q[name][field],q[labels[i]][field]-q[labels[j]][field])
    def validate(q,y,ci,field):
        marks(q,field)
        for i,n in enumerate(labels):
            same(q[n][field],y[i]);same(q[n]['ci'],ci[i])
    for k,d in c.items():
        assert d['proof']==a['proof']
        assert d['code']==digest(ROOT/'rank2'/f'identity_{k}.py')
        if k in ('mist','screens','controls'):
            assert d.get('controls',d.get('plan'))==digest(ROOT/'prereg/rank2_identity_controls.md')
        if k in ('format','budget'):
            assert d['plan']==digest(ROOT/'prereg/rank2_identity_details.md')
        assert len(d.get('panels',d.get('records',{})))==dict(mist=24,screens=4,format=2).get(k,30)
    for k,r in a['panels'].items():
        y=[r['widths']['grade'][r['rules'].index(s)][-1] for s in labels]
        ci=[[p[i] for p in r['policy_ci']] for i in range(4)]
        b=c['budget']['panels'][k]
        same(b['true'],y[1]-y[0])
        same(b['rho'],r['counts'][r['rules'].index('Pair')][0])
        for cap,reps in b['results'].items():
            for name,v in reps.items():
                same(v['regret'],max(b['true'],0)-v['overHistory'])
                same(v['overHistory'],b['true']*v['adoption'])
        variants=c['controls']['panels'][k]
        validate(variants['Primary'],y,ci,'grade')
        for variant,q in variants.items():
            if variant=='Primary':continue
            marks(q,'grade')
            for name,x in variants['Primary'].items():
                same(q[name]['grade']-x['grade'],q[name+' vs Primary']['grade'])
        for name,p in c['refit']['records'][k]['effects'].items():
            same(p['estimate'],y['HPOF'.index(name)] if len(name)==1 else r['effects'][name]['estimate'])
        if k.startswith('rbench/'):
            f=c['format']['panels'][k]
            validate(f['Primary'],y,ci,'grade')
            for name in set(f)-{'InputCeiling','Agreement'}:marks(f[name],'grade')
        elif k.startswith('mist/'):
            m=c['mist']['panels'][k]
            t=m['results']['primary']
            validate({**t['scores'],**t['effects']},y,ci,'estimate')
            for name,p in t['effects'].items():
                if name in r['effects']:same(p['ci'],r['effects'][name]['ci'])
            same(m['assessment'],r['assessment']['n'])
        else:
            s=c['screens']['panels'][k]
            same(s['support']['assessment']['items_total'],r['assessment']['n'])
            for m in s['cases'].values():marks({**m['scores'],**m['effects']},'estimate')
    for k,r in a['summary'].items():
        same(c['budget']['summary'][k]['advantage'],-r['effects']['H-P']['estimate'])
        for name in labels:
            x=r['scores'][name];y=c['controls']['summary'][k]['Primary'][name]
            same(x['estimate'],y['grade']);same(x['ci'],y['ci'])
        for name,p in c['refit']['summary'][k].items():
            same(p['estimate'],r['scores'][labels['HPOF'.index(name)]]['estimate']
                 if len(name)==1 else r['effects'][name]['estimate'])
    return dict(files={k:digest(p) for k,p in files.items()},checks=len(err),maximum=max(err))

if __name__=='__main__':
    z=check()
    print('PASS',z['checks'],z['maximum'])
    (DIR/'identity_check.json').write_text(json.dumps(z,indent=2)+'\n')
