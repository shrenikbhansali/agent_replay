"""Human-readable table for the prospective extra ALFWorld stream."""
from pathlib import Path
import json
from trace499 import ROOT,sha
from stream1166 import OUT,PLAN,LOCK
names={'hide':'Withhold on matches first','mix':'Random half','show':'Show on matches first',
       'memory':'Never show','visible':'Always show'}
models={'o37':'OLMo 3 7B','phi14':'Phi-4 14B'}

def diff(x):
    d,l,h=[0. if abs(value)<.005 else value for value in x]
    return f'{d:+.2f} ({l:.2f}, {h:.2f})'

def main():
    report=OUT/'paired.json'
    x=json.loads(report.read_text())
    assert x['plan']==sha(PLAN) and x['lock']==sha(LOCK)
    assert x['analysis']==sha(Path(__file__).with_name('report1166.py'))
    assert x['fields']==['unaided','assisted','average','attenuation']
    rows={(r['model'],r['arm'],r['support']):r for r in x['runs'].values()}
    assert len(rows)==len(x['runs'])==20
    for j,r in x['runs'].items():
        assert sha(OUT/j/'checked.json')==r['check']
    out=['# 1166 · Frozen agents on a separate stream of 120 household tasks','',
        '[Forecast](1166_pre.md) · [Allocation](../results/program/1166/allocation.json) · [Verified comparisons](../results/program/1166/paired.json) · [Run IDs](../directions/assisted-practice/results/runs.md) · [Interpretation](../directions/assisted-practice/results/README.md).','',
        'All models use their existing seed 115401 adapters with free text and a limit of 50 commands. The 120 new scenarios include 50 two-object tasks, 32 simple placements, 21 cleaning tasks, seven heating tasks, five cooling tasks and five light tasks. They occupy 20 rooms represented earlier in development. None of the scenario directories occurred in the first wave’s bank, teachers or probe. This is a prospective check within development. It is also a collection run for a later teaching experiment.','',
        '## What the forecast got right and wrong','']
    def item(test,text):
        out.append('- **'+('Met'if test else'Missed')+'** · '+text)
    y=x['forecast'];z=x['comparisons']['o37']['hide_minus_mix']['pp']
    item(y['olmo_unaided_at_least_five'],f'We predicted at least five points for preferential withholding over random practice on unaided OLMo. The observed difference was {z[0][0]:+.2f} points.')
    item(y['olmo_positive_average'],f'We predicted a positive OLMo advantage averaged over both deployment settings. The observed difference was {z[2][0]:+.2f} points.')
    item(y['positive_spread_both'],'We expected withholding to beat showing on matches without assistance on both models.')
    item(y['attenuates_both'],'We expected the absolute gap between those schedules to shrink with the aid restored on both models.')
    item(y['larger_on_olmo'],f'We expected a larger unaided spread on OLMo than on Phi. OLMo minus Phi was {diff(x["olmo_minus_phi_spread"][0])} points.')
    out+=['','These are component checks of an exploratory forecast. They share tasks and fitted policies. The two OLMo conditions together define the primary forecast. The comparison with never showing hints is a separate practical check. An interval spanning zero does not establish equivalence.','',
        '## All deployments and collection yield','',
        'Each pair is unaided / assisted. Cost is mean commands with every failure charged 50. The archive columns count commands from verified successes. The legal count excludes actions missing from the displayed menu. The last column gives tasks solved under both deployments and the subset with an identical full command sequence.','',
        '| Learner | Practice | Wins | Cost | Successful commands | Legal | Joint wins · identical |',
        '|---|---|---:|---:|---:|---:|---:|']
    for m,title in models.items():
        for a in ('memory','visible','hide','mix','show'):
            r=[rows[m,a,v]for v in ('none','cue')]
            win=' / '.join(str(j['archive']['successes'])for j in r)
            cost=' / '.join(f"{j['metrics']['cost']:.2f}"for j in r)
            num=' / '.join(str(j['archive']['commands'])for j in r)
            legal=' / '.join(str(j['archive']['legal'])for j in r)
            pair=x['overlap'][m][a+'_switch']
            out.append(f"| {title} | {names[a]} | {win} | {cost} | {num} | {legal} | {pair['both']} · {pair['same']} |")
    out+=['','## Paired comparisons','',
        'Cells show success differences in percentage points and 95% percentile intervals from 10,000 paired room resamples. The equal mix weights the two deployment regimes equally. Attenuation is the unaided difference minus the assisted difference. Intervals condition on one seed.','',
        '| Learner | Practice comparison | Unaided | Assisted | Equal mix | Attenuation |',
        '|---|---|---:|---:|---:|---:|']
    for m,title in models.items():
        for key,b in x['comparisons'][m].items():
            a,c=key.split('_minus_')
            out.append(f"| {title} | {names[a]} − {names[c]} | "+' | '.join(map(diff,b['pp']))+' |')
    out+=['','### Gains and losses against simple alternatives','',
        'Each cell gives previously lost tasks that become wins / previous wins that become losses after switching to preferential withholding under the same evaluation support.','',
        '| Learner | Baseline | Unaided | Assisted |','|---|---|---:|---:|']
    for m,title in models.items():
        for base in ('memory','mix'):
            pairs=x['comparisons'][m]['hide_minus_'+base]['paired']
            values=[str(pairs[v]['gains'])+' / '+str(pairs[v]['losses'])for v in ('none','cue')]
            out.append(f"| {title} | {names[base]} | "+' | '.join(values)+' |')
    original=json.loads((ROOT/'results/program/1160/wave1.json').read_text())
    freq=x['current']['families']
    out+=['','## Sensitivity to the task mix','',
        'This descriptive analysis was added after the first results arrived. It uses only seed 115401 and unaided deployment. Reweight the original six task-family differences by their frequencies on this new stream, then compare with the observed gap. Both sets of weights sum to one. The last column gives the observed difference under equal family weights. Some families now have just five tasks. The exercise cannot separate room and scenario effects. All differences are in percentage points.','',
        '| Learner | Practice comparison | Original | Original at new frequencies | New | New at equal frequencies |',
        '|---|---|---:|---:|---:|---:|']
    for m,title in models.items():
        for first,second in [('memory','visible'),('hide','mix'),('hide','show')]:
            target=first+'_minus_'+second
            new=x['comparisons'][m][target]['paired']['none']['by_family']
            ref,=[z for z in original['contrasts']if z['m']==m and z['mode']=='free'and z['seed']=='115401'
                  and z['view']=='none'and {z['source'],z['target']}=={first,second}]
            sign=1 if ref['target']==first else -1
            orig=ref['all']['by_family']
            assert set(orig)==set(new)==set(freq) and sum(freq.values())==120
            oldrate={k:sign*(t-s)/20 for k,(s,t)in orig.items()}
            newrate={k:(t-s)/freq[k]for k,(s,t)in new.items()}
            def project(rate):
                return (100*sum(rate.values())/6,100*sum(freq[k]*v for k,v in rate.items())/120)
            old,shifted=project(oldrate)
            balanced,actual=project(newrate)
            assert abs(old-sign*ref['all']['pp'][0])<.001
            assert abs(actual-x['comparisons'][m][target]['pp'][0][0])<.001
            out.append(f"| {title} | {names[first]} − {names[second]} | {old:+.2f} | {shifted:+.2f} | {actual:+.2f} | {balanced:+.2f} |")
    out+=['','## What a common-success comparison would keep','',
        'Changing the underlying agent can alter both the tasks solved and the route to success. Counts below hold deployment support fixed and include no further training. The recipient experiment still needs independent outcome measurement.','',
        '| Learner | First practice | Second practice | Support | Joint wins | Identical histories of commands | Commands on common tasks, first / second |',
        '|---|---|---|---|---:|---:|---:|']
    for m,title in models.items():
        for k,p in x['overlap'][m].items():
            if k.endswith('_switch'):continue
            a,b,v=k.split('_')
            u,w=p['common_commands']
            out.append(f"| {title} | {names[a]} | {names[b]} | {v} | {p['both']} | {p['same']} | {u} / {w} |")
    out+=['','[Rebuild this table](../src/table1166.py) from the immutable report. Each run required a complete parent receipt, the same adapter and device class, and a separate CPU replay. The next 212 scenarios in different rooms were excluded from scoring.']
    target=ROOT/'notes/1166_results.md'
    content='\n'.join(out)+'\n'
    if target.exists():assert target.read_text()==content
    else:
        with target.open('x')as f:f.write(content)
    print(target,sha(target))
if __name__=='__main__':main()
