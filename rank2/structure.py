"""Outcome-blind enrollment. Inspect identifiers, labels, layout and score *availability* only."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib,json,sys,os,re,zipfile,unicodedata
import pyarrow as pa
import pyarrow.parquet as pq
from rank2.acquire import ROOT,PRIVATE,sha
from itertools import groupby

def norm(q):
    return ' '.join(unicodedata.normalize('NFKC',q).casefold().split())

def signature(q):
    return hashlib.sha256(norm(q).encode()).hexdigest()

def datafiles(d):
    j=json.loads((ROOT/f'rank2/evidence/{d}_inputs.json').read_text())
    for obj in j['files']:
        p=PRIVATE/d/obj['file']
        assert sha(p)==obj['sha256']
        yield p

def jsonl(p):
    with p.open() as fp:
        for line in fp:
            if line.strip(): yield json.loads(line)

def hist(x): return dict(sorted(Counter(x).items()))

def summary(panels):
    # Label marginal feasibility only. A matching of two distinct occurrences per side
    # is possible iff both grades have at least two slots. No constraints on orientation.
    rows=[(signature(q),list(map(bool,y))) for q,y in panels]
    def count(f): return len({key for key,y in rows if f(sum(y),len(y)-sum(y))})
    return dict(rows=len(rows),prompts=count(lambda p,n:True),slots=hist(len(y) for q,y in rows),
                mixed=count(lambda p,n:min(p,n)>0),
                rewiring_2=count(lambda p,n:min(p,n)>=2),
                rewiring_5=count(lambda p,n:min(p,n)>=5),
                alternative_failure=count(lambda p,n:p>0 and n>=2))

def ppe_questions():
    import ppe
    with zipfile.ZipFile(ROOT/'.bench/oral/ppe/data.zip') as z:
        for t in ppe.TASKS:
            data=json.loads(z.read(f'data/{t}_best_of_k/{ppe.FIRST}.json'))
            for x in data: yield x['prompt']

def ace_files(paths,task,judge):
    return [p for p in paths if p.parent.name==f'acemath_{judge}_rm' and p.name.startswith(task+'_')]

def ace():
    paths=list(datafiles('ace'))
    for f in paths:
        if f.suffix!='.arrow': continue
        task=f.parent.name
        rows={}
        with pa.memory_map(str(f),'r') as source:
            for batch in pa.ipc.open_stream(source):
                for x in batch.select(['idx','question','score','pred']).to_pylist():
                    assert x['idx'] not in rows
                    rows[x['idx']]=x
        info={};valid=set(rows)
        for judge in ['7b','72b']:
            files=ace_files(paths,task,judge)
            seen=set()
            stats=Counter()
            for p in files:
                for x in jsonl(p):
                    i=x['idx']
                    if i in seen: stats['duplicate']+=1
                    seen.add(i)
                    if i not in rows: stats['foreign']+=1;continue
                    row=rows[i]
                    if x['score']!=row['score'] or x['pred']!=row['pred']:
                        stats['alignment_error']+=1;valid.discard(i)
                    if len(x['rm_score'])!=len(row['score']) or None in x['rm_score']:
                        stats['incomplete']+=1;valid.discard(i)
            valid &= seen
            info[judge]=dict(shards=len(files),ids=len(seen),issues=dict(stats))
        panels=[(r['question'],r['score']) for r in rows.values()]
        yield 'ace/'+task,panels,dict(coverage=info,complete=len(valid))

def quant():
    paths=list(datafiles('quant'))
    items={x['id']:x for x in jsonl(PRIVATE/'quant/data/items.jsonl')}
    for f in paths:
        if f.parent.name!='candidates':continue
        gen=f.name.split('__')[0]
        byq=defaultdict(dict)
        for x in pq.read_table(f,columns=['question_id','cand','correct'],use_threads=False).to_pylist():
            i=x['question_id']; j=x['cand']
            assert j not in byq[i]
            byq[i][j]=x['correct']
        coverage={}
        for p in paths:
            if p.parent.name!='scores' or not p.name.startswith(gen+'__'): continue
            # Projection excludes score, step scores, token counts and labels.
            t=pq.read_table(p,columns=['split','question_id','cand'],use_threads=False).to_pylist()
            ks=[(x['question_id'],x['cand']) for x in t if x['split']=='eval']
            assert len(ks)==len(set(ks))
            needed={(i,j) for i in byq for j in byq[i]}
            coverage[p.name.split('__')[1]]=dict(keys=len(ks),missing=len(needed-set(ks)),extra=len(set(ks)-needed))
        for source in sorted({items[i]['source'] for i in byq}):
            panels=[(items[i]['question'],list(x.values())) for i,x in byq.items() if items[i]['source']==source]
            yield 'quant/'+gen+'/'+source,panels,dict(generator_coverage=coverage)

def rb():
    rows=pq.read_table(next(datafiles('rbsource')),use_threads=False).to_pylist()
    # IDs collide both within and across subsets. Verify the full positional join.
    src=[str(x['id']) for x in rows]
    info={}
    for p in datafiles('rb'):
        doc=json.load(p.open())
        ids=[str(x) for x in doc['id']]
        assert len(ids)==len(rows)
        stats=Counter()
        for k,i in enumerate(ids):
            x=rows[k]
            if i!=src[k]: stats['row_id']+=1
            if x['subset']!=doc['subset'][k] or x['num_correct']!=doc['num_correct'][k]: stats['meta']+=1
            if len(doc['scores'][k])!=x['total_completions'] or None in doc['scores'][k]: stats['incomplete']+=1
            txt=doc['text'][k]
            if not isinstance(txt,list) or len(txt)!=x['total_completions']: stats['text_layout']+=1
            else:
                for body,reply in zip(txt,x['chosen']+x['rejected']):
                    if norm(reply) not in norm(str(body)): stats['reply_mismatch']+=1
        info[p.stem]=dict(rows=len(ids),unique_ids=len(set(ids)),issues=dict(stats))
    for section in sorted(set(x['subset'] for x in rows)):
        panels=[(x['prompt'],[1]*x['num_correct']+[0]*x['num_incorrect']) for x in rows if x['subset']==section]
        yield 'rb/'+section,panels,dict(models=len(info))
    yield 'rb/all',[(x['prompt'],[1]*x['num_correct']+[0]*x['num_incorrect']) for x in rows],dict(coverage=info)

def strict():
    reference=None
    coverage={}
    for p in datafiles('strict'):
        keys={}
        for x in jsonl(p):
            key=x['problem_id'],x['candidate_index']
            assert key not in keys
            keys[key]=x['is_correct']
        if reference is None: reference=keys
        coverage[p.stem]=dict(size=len(keys),same_keys_and_labels=reference==keys)
    rows=defaultdict(list)
    for (k,j),grade in reference.items(): rows[k].append(grade)
    yield 'strict/gsm8k',list(rows.items()),dict(coverage=coverage,unit='nominal problem ID only. Needs prompt crosswalk.')

def main(study):
    questions={signature(x) for x in ppe_questions()}
    results={}
    for key,panels,meta in globals()[study]():
        out=summary(panels)
        ids={signature(q) for q,_ in panels}
        out.update(ppe_exact_overlap=len(ids&questions) if study!='strict' else None,**meta)
        print(key,str(out)[:320])
        results[key]=out
    path=Path(os.environ['RANK_PRIVATE'])/(study+'.json')
    path.write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
