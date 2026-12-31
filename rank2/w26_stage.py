"""WMT26 covered translations and judges. Inspect masks and identifiers only."""
from pathlib import Path
import os,json,hashlib
from collections import Counter,defaultdict
import pyarrow.parquet as pq
from rank2.decision import save
from rank2.acquire import ROOT,sha
from rank2.mt_enroll import norm,hid
from rank2.mt_data import metadata

DATA=ROOT/'.bench/rank2/wmt26'
PIN='99e33155f88540c0c2855b810e42d5f3eab63fe7'
URL=f'https://huggingface.co/datasets/wmt/wmt26-mteval-data/resolve/{PIN}/'
SOURCES={'wmt26-grand.parquet':('wmt26-grand.parquet','a61675552cebb68fb8303cf08a23fbec31e5bb4e0bd26a1fdee1a9bfafc2fb7a'),
 'systems.parquet':('data/systems/evaluation-00000.parquet','1e22a5e39ee7d6ac96ebc82cdd7f71b55075be7568a0138b8595cfc5ba89e505'),
 'mt_systems.parquet':('data/mt_systems/evaluation-00000.parquet','32055badc5e899567a8b3338af2f4f4cdc8a4a6b1af90197f6f7cd57405431d1')}
def inspect():
    assert all(sha(DATA/k)==v for k,(_,v) in SOURCES.items())
    t=pq.ParquetFile(DATA/'wmt26-grand.parquet')
    assert t.metadata.num_rows==26885
    models={d['run_id']:d for d in pq.read_table(DATA/'systems.parquet').to_pylist() if 'task2' in d['tasks']}
    system={d['system'] for d in pq.read_table(DATA/'mt_systems.parquet').to_pylist() if d['system_type']=='mt'}
    return t,models,system

def dataset(t,columns):
    for b in t.iter_batches(batch_size=64,columns=columns,use_threads=False):
        for x in b.to_pylist():
            item=x['item_id'].split('_###_')
            assert len(item)==6
            if item[0]!='official':continue
            yield item,x

def obj(x):
    if x is None:return []
    return json.loads(x,parse_float=str,parse_int=str,parse_constant=str) or []

def good(val):
    return val is not None and str(val).lower() not in ('nan','none','null','')

def col(m,run,t):
    if not m['is_baseline']:choices=[f'submission__task2__{run}__predictions']
    elif run.isdigit():choices=[f'baseline__task2__{run}__predictions']
    else:choices=[f'baseline__task1_deduplicated__{run}_task1__deduplicated__predictions',
                  f'baseline__task1__{run}_task1__predictions']
    return next((c for c in choices if c in t.schema_arrow.names),None)

def stage():
    t,models,system=inspect()
    print('metadata pinned',len(system),len(models),flush=True)
    columns={run:col(m,run,t) for run,m in models.items() if run!='gpt56_sol_xhigh_no_ref'}
    print('unmapped', [k for k,v in columns.items() if v is None],flush=True)
    columns={k:v for k,v in columns.items() if v is not None}
    old,g,s=metadata()
    prev={r.source for p in old for r in p.rows}
    panels={};freq=Counter();hist=Counter()
    cols=['item_id','src','hyps','ground_truth__record']+list(columns.values())
    for item,x in dataset(t,cols):
        _,src,tgt,domain,doc,index=item
        key=src+'~'+tgt
        if key not in panels:
            panels[key]=dict(n=0,docs=set(),scores=Counter(),complete=Counter(),rated_complete=Counter(),
                 grade=Counter(),size=Counter(),rated=Counter(),attempts=Counter(),overlap=0,blanks=0,
                 duplicate=0,domains=Counter(),triples=Counter(),all=Counter(),repeated=Counter())
        q=panels[key];q['n']+=1;q['docs'].add((domain,doc));q['domains'][domain]+=1
        q['overlap']+=int(hid(norm(x["src"])) in prev)
        h=obj(x['hyps']);ids=system.intersection(h)
        assert ids
        q['all'].update(sorted(ids))
        q['size'][len(ids)]+=1
        c=Counter()
        truth=obj(x['ground_truth__record'])
        freq[len(truth)]+=1
        for record in truth:
            for screen in record['screens']:
                slots=screen['task2_pred']
                q['triples'][len(slots)]+=1
                c.update([k for k,v in slots.items() if k in ids and good(v)])
        y=set(c)
        q['grade'].update(sorted(y));q['rated'][len(y)]+=1
        q['attempts'].update(sorted(c.values()))
        q['repeated'].update(sorted(k for k,v in c.items() if v>1))
        q['blanks']+=sum(not str(h[k]).strip() for k in y)
        q['duplicate']+=len(y)-len({norm(h[k]) for k in y})
        if not y:continue
        for run,name in columns.items():
            preds=obj(x[name]);hist[len(preds)]+=1
            if not preds:continue
            ids2=set()
            for z in preds:ids2.update(k for k,v in z.get('task2_pred',{}).items() if good(v))
            q['scores'][run]+=len(y&ids2)
            q['complete'][run]+=int(ids<=ids2)
            q['rated_complete'][run]+=int(y<=ids2)
    for k,q in sorted(panels.items()):
        q['docs']=len(q['docs'])
        q['fully_rated']=[s for s,c in sorted(q['grade'].items()) if c==q['n']]
        q['judges']=[s for s,c in sorted(q['rated_complete'].items()) if c==q['n']-q['rated'][0]]
        print(k,q['n'],q['docs'],len(q['grade']),len(q['fully_rated']),len(q['judges']),q['overlap'],
             q['rated'].most_common(3),flush=True)
    assert panels
    return dict(job=os.environ['SLURM_JOB_ID'],pin=PIN,code=sha(Path(__file__)),source=SOURCES,panels=panels,
        judgments=freq,outputs=hist,
        models={k:dict(column=columns.get(k),name=m['name'],reference=m['uses_reference']) for k,m in models.items()})

if __name__=='__main__':
    record=stage()
    save(Path(os.environ['RANK_PRIVATE'])/'w26_stage.json',record)
    print('PASS',len(record['panels']))
