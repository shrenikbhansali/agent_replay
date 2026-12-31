"""Cross-check promoted summaries and their locked actions, without private rows."""
from pathlib import Path
import json,hashlib,math,sys

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'rank2/evidence'
OUT=DIR/'expansion_check.json'
FILES=dict(aux='identity_aux',exp='expansion_assessment',coal='coalition_assessment')
PRIMARY=['bbh','korbench','finqa','medqa','kandk']
SENS=['bbh','medqa','kandk']
ALL=PRIMARY+['humaneval','mbpp']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def avg(vals):
    x=list(vals)
    return math.fsum(x)/len(x)
def read(p):return json.loads(p.read_text())
def validate():
    assert __debug__
    files={k:DIR/(s+'.json') for k,s in FILES.items()}
    files.update({s:ROOT/'prereg'/('rank2_'+s+'.json') for s in
                  ['identity_aux','expansion_forecast','coalition_forecast']})
    aux,exp,coal=(read(files[k]) for k in FILES)
    a,f,c=(read(files[k]) for k in ['identity_aux','expansion_forecast','coalition_forecast'])
    assert a['sealed'] and f['sealed'] and c['sealed']
    assert aux['lock']==sha(files['identity_aux'])
    assert exp['inputs']['lock']==coal['inputs']['expansion']==c['lock']==sha(files['expansion_forecast'])
    assert coal['inputs']['lock']==sha(files['coalition_forecast'])
    assert exp['seed']==coal['seed']==2026123161 and exp['draws']==coal['draws']==16384
    assert set(exp['panels'])==set(coal['panels'])==set(ALL)==set(f['forecast'])==set(c['forecast'])
    assert set(aux['panels'])==set(ALL+['livecodebench','mmlupro'])
    assert set(exp['summary'])==set(coal['summary'])=={'five','three'}
    tested=[]
    def eq(x,y):
        tested.append(abs(x-y))
        assert abs(x-y)<1.e-7,(x,y)
    def check_stats(row):
        for k,v in row['statistics'].items():
            assert v['low01']<=v['low05']+1.e-9 and v['ci'][0]<=v['ci'][1]+1.e-9
        return {k:v['estimate'] for k,v in row['statistics'].items()}
    for name in ALL:
        e=exp['panels'][name];q=coal['panels'][name];u=aux['panels'][name]['common20']
        lock=a['panels']['rbench/'+name];rec=f['forecast'][name]
        assert rec==e['locked_forecast'] and c['forecast'][name]==q['screen']
        assert sorted(rec['order'])==list(range(20)) and rec['order']==q['screen']['order']
        assert rec['order'][0]==lock['system'] and rec['judge']==lock['choices']['Pair']==q['screen']['judge']
        x=check_stats(e);y=check_stats(q)
        for l,r in [('H','History'),('UniformPair','Pair'),('UniformPairOffset','PairOffset')]:
            eq(x[l],u[r]['estimate'])
        eq(x['UniformTies/A'],x['UniformPair'])
        for policy in ['','PairOffset/','Full/','Borda/','UniformTies/','Oracle/']:
            eq(x['H'],x[policy+'H'])
            for gap in ['S-A','S-H','A-H']:
                eq(x[policy+gap],x[policy+gap[0]]-x[policy+gap[-1]])
        for base in ['Random4','WithH4']:
            eq(x['S-'+base],x['S']-x[base])
        prof=e['profiles']
        for key in rec['hashes']:
            t=prof[key]
            v,o,w=t['value'],t['oracle'],t['events']
            assert len(v)==len(o)==20
            eq(v[0]*100,x['H'])
            assert all(b>=a-1.e-10 for a,b in zip(o,o[1:]))
            for j in range(20):
                assert v[j]<=o[j]+1.e-9
                eq(prof['Pair']['oracle'][j],o[j])
                if j:
                    eq(v[j]-v[j-1],t['marginal_gain'][j-1]-t['marginal_loss'][j-1])
                    assert t['marginal_gain'][j-1]+t['marginal_loss'][j-1]<=t['marginal_switch'][j-1]+1.e-9
            eq(v[3]-v[-1],w['win']-w['loss'])
            eq(w['switch'],w['win']+w['loss']+w['flat'])
            eq(w['headroom'],o[-1]-o[3]);eq(w['all_failed'],1-o[3])
            assert w['found']<=w['headroom']+1.e-9
            if w['rescue'] is not None:eq(w['found'],w['headroom']*w['rescue'])
            if not key.startswith('Raw'):
                for l,j in zip('HSA',[0,3,-1]):
                    eq(100*v[j],x[('' if key=='Pair' else key+'/')+l])
        for j,t in enumerate(prof['best_raw']):
            eq(t,max(v['value'][j] for k,v in prof.items() if k.startswith('Raw')))
        for k,v in rec['plan'].items():eq(x['Forecast'+k],x[v['choose']])
        for k,v in rec['choose_H'].items():eq(x['Switch'+k],x['H' if v else 'UniformPairOffset'])
        for k,r in q['details'].items():
            d={l.split('/')[-1]:v for l,v in y.items() if l.startswith(k+'/')}
            assert all(r[t]==v for t,v in q['screen']['plans'][k]['future'].items())
            eq(d['Joint'],d['Sum']-d['MaskedGain']+d['MaskedLoss'])
            eq(d['Joint'],d['RetainedGain']-d['RetainedLoss'])
            eq(d['MaskedGain'],d['LostGain']+d['Redundant'])
            eq(d['Joint'],d['Return']-x['S']);eq(d['vsFull'],d['Return']-x['A'])
            eq(d['Joint'],100*r['joint']);eq(d['Sum'],100*sum(r['individual']))
            eq(d['Single'],d['Sum']/max(1,len(r['admit'])))
            assert r['joint_cost']==2*r['changed']<=r['separate_cost']
            for lo,hi in r['bounds'].values():assert lo-1.e-7<=r['joint']<=hi+1.e-7
        eq(y['All/Joint'],-x['S-A'])
    for label,keys in [('five',PRIMARY),('three',SENS)]:
        for z in [exp,coal]:
            for k,v in check_stats(z['summary'][label]).items():
                eq(v,avg(z['panels'][j]['statistics'][k]['estimate'] for j in keys))
        x=exp['summary'][label]
        for key in keys:
            for j,gap in enumerate(['S-A','S-H']):
                eq(x['delete'][key][j],avg(exp['panels'][k]['statistics'][gap]['estimate'] for k in keys if k!=key))
        gaps=['S-A','S-H']
        ok=all(x['statistics'][k]['low05']>0 for k in gaps)
        assert x['positive']==ok
        assert x['substantial']==(ok and min(x['statistics'][k]['estimate'] for k in gaps)>=2
                                    and min(min(vals) for vals in x['delete'].values())>0)
        for k,forecast in x['forecast'].items():
            for i,gap in enumerate(gaps):
                truth=[exp['panels'][j]['statistics'][gap]['estimate'] for j in keys]
                pred=[f['forecast'][j]['plan'][k]['gaps'][i] for j in keys]
                eq(forecast['absolute'][i],avg(abs(t-p) for t,p in zip(truth,pred)))
                eq(forecast['correct'][i],sum(abs(t)>1.e-9 and p*t>0 for t,p in zip(truth,pred)))
        for k,r in x['regret'].items():
            def value(j,method):return exp['panels'][j]['statistics'][method]['estimate']
            eq(r,avg(max(value(j,o) for o in 'HSA')-value(j,k) for j in keys))
    result=dict(script=sha(Path(__file__)),arithmetic_checks=len(tested),maximum_residual=max(tested),
                files={str(f.relative_to(ROOT)):sha(f) for f in files.values()})
    return result
if __name__=='__main__':
    a=validate()
    if sys.argv[1:]==['record']:OUT.write_text(json.dumps(a,indent=2)+'\n')
    assert read(OUT)==a
    print('PASS',a['arithmetic_checks'],a['maximum_residual'])
