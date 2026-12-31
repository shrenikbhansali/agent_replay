"""Prepare a shared prompt graph and splits before computing any selection outcomes.

Each component is assigned to one population. Repeated or near-identical problems
within population contribute one independently chosen row. Never join on RB2 ID.
"""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib, json, re, os, math
import pyarrow as pa
import pyarrow.parquet as pq
from rank2.structure import ppe_questions, jsonl, norm, signature, datafiles, PRIVATE, ROOT

SALT='acl-rank2-20261231-cohort1'
SETTINGS=['college_math','gaokao2023en','minerva_math','olympiadbench']
FOLDS=['pilot','selection','deployment']
PANEL_ORDER=['ppe','college_math','gsm','rb','gaokao2023en','minerva_math','olympiadbench','math_extra']
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def hashed(*items): return digest(json.dumps([SALT,*items],separators=(',',':')))

def ace_rows(task,columns):
    f=PRIVATE/f'ace/{task}/data-00000-of-00001.arrow'
    with pa.memory_map(str(f),'r') as source:
        for b in pa.ipc.open_stream(source):
            yield from b.select(columns).to_pylist()

def quant_rows():
    f=PRIVATE/'quant/data/items.jsonl'
    items={x['id']:x for x in jsonl(f)}
    cand=PRIVATE/'quant/store/candidates/qwen2.5-1.5b__eval.parquet'
    groups=defaultdict(dict)
    for r in pq.read_table(cand,columns=['question_id','cand','correct','text'],use_threads=False).to_pylist():
        groups[r['question_id']][r['cand']]=(r['correct'],r['text'])
    for q,sub in sorted(groups.items()):
        assert len(sub)==32
        entry=items[q]
        slots=sorted(sub)
        yield q,entry,slots,[sub[k][0] for k in slots],[sub[k][1] for k in slots]

def rb_rows():
    return pq.read_table(next(datafiles('rbsource')),use_threads=False).to_pylist()

def rb_check(rows):
    # Confirm exact source position by testing all text, including every distractor.
    issues={}; blocked=set()
    for f in datafiles('rb'):
        doc=json.load(f.open())
        stats=Counter(); mismatch=Counter()
        for i,x in enumerate(rows):
            if str(x['id'])!=str(doc['id'][i]):mismatch[x['subset']]+=1
            assert x['subset']==doc['subset'][i] and x['num_correct']==doc['num_correct'][i]
            ok=True
            for body,reply in zip(doc['text'][i],x['chosen']+x['rejected'],strict=True):
                text=norm(body)
                if norm(reply) not in text: stats['answer']+=1;ok=False
                if norm(x['prompt']) not in text: stats['prompt']+=1;ok=False
                # Verify response is present *after* the user text, even if repeated in it.
                if text.rfind(norm(reply))<text.find(norm(x['prompt']))+len(norm(x['prompt'])):
                    stats['answer_position']+=1;ok=False
            if not ok: blocked.add(i)
        issues[f.stem]=dict(text_errors=dict(stats),id_change=dict(mismatch))
    return issues,blocked

def collect():
    # Row fields are internal and kept private. No RM scores enter this pipeline.
    records=defaultdict(list)
    def add(panel,key,q,grade,text,source):
        assert q and len(grade)==len(text)
        if text:
            assert all(isinstance(x,str) for x in text)
        records[panel].append(dict(key=key,q=norm(q),source=source,passes=sum(grade),
            slots=len(grade),unique=len(set(text)),empty=sum(not x.strip() for x in text)))
    for i,q in enumerate(ppe_questions()):
        add('ppe',i,q,[],[],'ppe')
    for task in SETTINGS:
        for x in ace_rows(task,['question','code','score','idx']):
            add(task,x['idx'],x['question'],x['score'],x['code'],task)
    for i,x,keys,y,txt in quant_rows():
        add('gsm' if x['source']=='gsm8k-test' else 'math_extra',i,x['question'],y,txt,x['source'])
    rows=rb_rows()
    issues,excluded=rb_check(rows)
    for i,x in enumerate(rows):
        if x['subset']=='Ties' or i in excluded:continue
        add('rb',i,x['prompt'],[1,0,0,0],x['chosen']+x['rejected'],x['subset'])
    return records,issues,len(excluded)

def clusters(texts):
    # Exact normalized matches share an index already. Use token 4-grams for
    # containment (wrapped prompts) and near copies. Misspellings may survive.
    words=[re.findall(r'\w+|[^\s\w]',x) for x in texts]
    parent=list(range(len(texts)))
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def merge(i,j):
        i,j=find(i),find(j)
        if i!=j:parent[max(i,j)]=min(i,j)
    def grams(row):
        if len(row)<4:return {tuple(row)}
        return {tuple(row[t:t+4]) for t in range(len(row)-3)}
    features=[grams(x) for x in words]
    counts=Counter(v for q in features for v in q)
    index=defaultdict(list)
    # Ascending length makes the overlap threshold depend only on prior j.
    # A qualifying pair must share one of j's first |j|-ceil(.85|j|)+1 grams.
    for i in sorted(range(len(texts)),key=lambda i:len(features[i])):
        g=features[i]
        seen={j for v in g for j in index[v]}
        for j in seen:
            h=features[j]
            shared=len(g&h)
            if shared*100>=85*len(h) and (len(h)>=5 or shared==len(h)==len(g)):
                merge(i,j)
        for v in sorted(g,key=lambda v:(counts[v],v))[:len(g)-math.ceil(.85*len(g))+1]:
            index[v].append(i)
    return [find(i) for i in range(len(texts))]

def run(outdir):
    records,issues,blocked=collect()
    texts=sorted({x['q'] for panel in records.values() for x in panel})
    mapping=dict(zip(texts,clusters(texts)))
    occupied=set(); summary={}; chosen={}
    for panel in PANEL_ORDER:
        rows=records[panel]
        eligible=defaultdict(list)
        for r in rows: eligible[mapping[r['q']]].append(r)
        prior=len(occupied.intersection(eligible))
        units=[]
        for group,values in eligible.items():
            if group in occupied:continue
            selected=min(values,key=lambda x:hashed('representative',panel,x['key']))
            units.append((hashed('partition',texts[group]),selected))
        occupied.update(eligible)
        if panel=='ppe':continue
        # Fixed n_pilot and common fraction deployment. Stratify by RB2 subset.
        by_source=defaultdict(list)
        for rank,item in units:by_source[item['source']].append((rank,item))
        chosen[panel]={k:[] for k in FOLDS}
        desc={}
        for source,items in sorted(by_source.items()):
            n=len(items)
            q=round(n*.20); start=q+round(n*.4)
            for j,(rank,item) in enumerate(sorted(items)):
                group=FOLDS[int(j>=q)+int(j>=start)]
                chosen[panel][group].append(item['key'])
        for group in FOLDS:
            keys=set(chosen[panel][group])
            subset=[x for _,x in units if x['key'] in keys]
            assert len(subset)==len(keys)
            desc[group]=dict(n=len(keys),mixed=sum(0<x['passes']<x['slots'] for x in subset),
                all_distinct=sum(x['unique']==x['slots'] for x in subset),
                empty_texts=sum(x['empty'] for x in subset),
                fingerprint=hashed(panel,group,chosen[panel][group]))
        summary[panel]=dict(raw=len(rows),unique=len(set(r['q'] for r in rows)),
            clusters=len(eligible),excluded_cross_panel=prior,parts=desc)
        print(panel,len(rows),len(eligible),prior,[(k,x['n'],x['mixed'],x['all_distinct']) for k,x in desc.items()])
    print('RB2 blocked',blocked)
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/'cohort.json').write_text(json.dumps(dict(panels=summary,rb_issues=issues,rb_text_blocked=blocked),indent=2)+'\n')
    (outdir/'split.json').write_text(json.dumps(chosen,sort_keys=True)+'\n')
def split(panel,part):
    home=ROOT/'.bench/rank2/cohort'
    ref=json.loads((ROOT/'rank2/evidence/cohort.json').read_text())
    keys=json.loads((home/'split.json').read_text())[panel][part]
    assert hashed(panel,part,keys)==ref['panels'][panel]['parts'][part]['fingerprint']
    return keys
if __name__=='__main__':run(Path(os.environ['RANK_PRIVATE']))
