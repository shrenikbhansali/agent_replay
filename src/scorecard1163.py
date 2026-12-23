"""Generate a compact, static and self-contained summary from CPU checked ALFWorld runs."""
import json,sys,os,collections,datetime
from pathlib import Path
import report1160 as r
from trace499 import ROOT,sha,hx,put
DEST=ROOT/'directions/assisted-practice/results'
TEMPLATE=ROOT/'src/scorecard1163.html'
STUDY=ROOT/'results/program/1160'
NAMES=dict(o37='OLMo 3 7B',gr8='Granite 3.3 8B',phi14='Phi-4 14B',ms24='Mistral Small 24B',gemma412='Gemma 4 12B')
ARMS=dict(base='Original weights',hash='Hash collector',human='Authored prior',memory='Never show',visible='Always show',
          mix='Random half',hide='Withhold on matches first',show='Show on matches first',
          latehide='Fixed starts · withhold later',lateshow='Fixed starts · show later',
          mixblank='Empty · random',hideblank='Empty · withhold first',showblank='Empty · show first')
def build(tag):
    assert tag.isalnum()
    raw=r.summarize()
    report=STUDY/(tag+'.json')
    if report.exists():assert json.loads(report.read_text())==raw
    else:put(report,raw)
    clean=r.cleankeys()
    data=[];ordered=[]
    for j,row in raw['runs'].items():
        source=next(p for p in [r.s.OUT/j,r.g.OUT/j,ROOT/'results/program/1161'/row['support']/j]if (p/'checked.json').is_file())
        cert=json.loads((source/'checked.json').read_text())
        ref=cert.get('training')
        if ref and ref.get('assignment'):
            key=(row['m'],row['seed'],row['arm'].removesuffix('blank'))
            ordered.append((key,ref['assignment'],ref['counts'],row['labels']))
        cases=[json.loads(line) for line in (source/'trace.jsonl').read_text().splitlines()]
        kept=[x for x in cases if x['key']in clean]
        assert len(kept)==raw['clean_n']
        clean_score=r.s.metrics(kept)
        assert clean_score['wins']['50']==row['clean_wins']
        data.append(dict(job=j,verify=cert['verifier'],clean=clean_score,**row))
    mask={}
    for k,assignment,count,label in ordered:
        assert count['cue']==888 and count['matched']==670
        if k in mask:assert mask[k]==(assignment,count,label)
        mask[k]=(assignment,count,label)
    data.sort(key=lambda x:(list(NAMES).index(x['m']),x['seed'],x['mode'],list(ARMS).index(x['arm']),x['support']))
    stream=[]
    proof=ROOT/'results/program/1166/paired.json'
    if proof.is_file():
        other=json.loads(proof.read_text())
        assert other['lock']==sha(proof.parent/'allocation.json') and len(other['runs'])==20
        for j,y in other['runs'].items():
            assert y['check']==sha(proof.parent/j/'checked.json')
            parent=raw['runs'][y['parent']]
            assert (parent['m'],parent['arm'],parent['seed'])==(y['model'],y['arm'],'115401')
            stream.append(dict(job=j,verify=y['verifier'],m=y['model'],seed='115401',arm=y['arm'],
                               mode='free',support=y['support'],metrics=y['metrics']))
    payload=dict(models=NAMES,arms=ARMS,observations=data,stream=stream,clean_n=len(clean),snapshot=tag)
    contents=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    assert '<'not in contents
    html=TEMPLATE.read_text().replace('@@PAYLOAD@@',contents)
    assert '@@' not in html
    (DEST/'explore.html').write_text(html)
    markdown=['# Checked ALFWorld runs','',f'This [snapshot](../../../results/program/1160/{tag}.json) contains {len(data)} complete 120-game evaluations. [Explore offline](explore.html) · [Methods](../experiments/README.md) · [Interpretation](README.md).',
      '', 'All rows use development games from the training source. The 105-game subset excludes bank scenarios. The 10 and 50 columns give cumulative wins by action budget. Failures cost 50. Off-menu counts are commands, not games. GPU and CPU numbers locate jobs and their checks. A dash in the interactive view denotes missing evidence. Seed identifies training initialization and order. Frozen baselines do not train.',
      '','| Learner | Seed | Controller | Practice | Deployment | 10 | 50 | 50 on 105 | Cost | Off-menu | GPU | CPU |','|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in data:
        y=x['metrics']
        markdown.append(f"| {NAMES[x['m']]} | {x['seed']} | {x['mode']} | {ARMS[x['arm']]} | {x['support']} | {y['wins']['10']} | {y['wins']['50']} | {x['clean_wins']} | {y['cost']:.2f} | {y['illegal']} | {x['job']} | {x['verify']} |")
    markdown+=['','## Placement counts','', 'All schedules use 888 cue slots out of 1,776. A match means the proposed location agrees with the demonstrated search command. Of 670 matching slots, the following counts receive the cue. The other displayed cues occur on nonmatching steps. A short trajectory can contribute repeated presentations of a state. If a constant-message control has finished, its schedule hash, counts and labels must agree with the corresponding informative fit.','','| Learner | Seed | Schedule | Matching slots shown | Distinct states presented under both views |','|---|---|---|---:|---:|']
    for (m,seed,k),(a,c,l)in sorted(mask.items()):
        markdown.append(f"| {NAMES[m]} | {seed} | {ARMS[k]} | {c['matched_shown']} | {c['both']} |")
    markdown+=['','## Paired effects','', 'Target minus source in percentage points, with 95% percentile intervals over 10,000 room resamples, conditional on the fitted weights. Positive means the target won more games. A deployment swap changes the cue for the same always-shown student. Other rows compare learners with the same evaluation support. These are exploratory comparisons with multiple outcomes.','','| Learner | Seed | Controller | Deployment | Target minus source | All 120 | Excluding bank scenarios |','|---|---|---|---|---|---:|---:|']
    def fmt(pp):
        a,b,c=pp;return f'{a:+.2f} [{b:+.2f}, {c:+.2f}]'
    for x in raw['contrasts']:
        name=lambda arm:arm if x['view']=='swap'else ARMS[arm]
        markdown.append(f"| {NAMES[x['m']]} | {x['seed']} | {x['mode']} | {x['view']} | {name(x['target'])} − {name(x['source'])} | {fmt(x['all']['pp'])} | {fmt(x['sensitivity']['pp'])} |")
    if stream:
        markdown+=['','## Separate collection stream · 1166','',
          '[Forecast](../../../notes/1166_pre.md) · [Receipt](../../../results/program/1166/paired.json). Each row uses the same adapter as its corresponding original run. These 120 tasks span 20 rooms and a different mix of task families. Keep the two panels separate.','','| Learner | Practice | Deployment | 10 | 50 | Cost | Off-menu | GPU | CPU |','|---|---|---|---:|---:|---:|---:|---:|---:|']
        for x in sorted(stream,key=lambda x:(x['m'],list(ARMS).index(x['arm']),x['support'])):
            y=x['metrics']
            markdown.append(f"| {NAMES[x['m']]} | {ARMS[x['arm']]} | {x['support']} | {y['wins']['10']} | {y['wins']['50']} | {y['cost']:.2f} | {y['illegal']} | {x['job']} | {x['verify']} |")
    (DEST/'runs.md').write_text('\n'.join(markdown)+'\n')
    print(tag,len(data),sha(report),sha(DEST/'explore.html'))
if __name__=='__main__':build(sys.argv[1])
