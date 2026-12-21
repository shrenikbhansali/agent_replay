"""Aggregate-only initial checks of two pinned public benchmarks. No backend or model calls."""
from cl_delta import ROOT,fp,sha
from cl_delta_report import DEST,save
from collections import defaultdict,Counter
from pathlib import Path
import unicodedata,csv,ast,statistics,json,re
DATA=ROOT/'external/cl-data'
TWO=DATA/'personamem2/benchmark/text/train.csv'
THREE=DATA/'personamem3/samples/persona_queries.csv'
OUT=DEST/'personal_screen'
csv.field_size_limit(20000000)
def parse(x):
    try:return json.loads(x)
    except (ValueError,TypeError):
        try:return ast.literal_eval(x)
        except (ValueError,SyntaxError,TypeError):return None
def normal(x):return ' '.join(unicodedata.normalize('NFKC',x).casefold().split())
def tokens(x):return set(re.findall(r"\w+",normal(x)))
def overlap(a,b):return len(a&b)/max(1,len(a|b))
def fractional(xs):
    winners=[i for i,k in enumerate(xs)if k==max(xs)]
    return (1/len(winners))if 0 in winners else 0.
def quality(answers,q,pref,snip):
    words=[tokens(a)for a in answers]
    lengths=[len(normal(a).split())for a in answers]
    return dict(longest=fractional(lengths),shortest=fractional([-a for a in lengths]),
        actual_words=lengths[0],negative_words=statistics.mean(lengths[1:]),
        query=fractional([overlap(a,tokens(q))for a in words]),
        snippet=fractional([overlap(a,tokens(snip))for a in words]),
        preference=fractional([overlap(a,tokens(pref))for a in words]))
def prepared(r):
    if r['who']!='self'or r['sensitive_info']!='False':return None
    qs=parse(r['user_query'])
    choices=parse(r['incorrect_answers'])
    rel=parse(r['related_conversation_snippet'])
    if not(isinstance(qs,dict)and qs.get('role')=='user'and isinstance(qs.get('content'),str)):return None
    if not (isinstance(choices,list)and len(choices)==3 and all(isinstance(c,str)and c.strip() for c in choices)):return None
    if not(isinstance(rel,list)and rel and all(isinstance(v,dict)and isinstance(v.get('content'),str)for v in rel)):return None
    q=qs['content'];snip=' '.join(z['content']for z in rel)
    if not (snip.strip()and q.strip()and r['preference'].strip()and r['correct_answer'].strip()):return None
    answers=[r['correct_answer'],*choices]
    if len({normal(x)for x in answers})!=4:return None
    return q,snip,answers
def two():
    assert sha(TWO)=='62abb042f529818a22be4ced84b683364f000af68608008c20186527740276d6'
    cols=Counter();topics=Counter();people=Counter();valid=Counter();quality0=Counter()
    shared=defaultdict(set);preference=defaultdict(set);related=defaultdict(set)
    with TWO.open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            u=r['persona_id'];people[u]+=1
            cols['total']+=1
            cols['updated']+=int(r['updated']=='True')
            cols['sensitive']+=int(r['sensitive_info']=='True')
            cols['own']+=int(r['who']=='self')
            if r['who']=='self'and r['sensitive_info']=='False':cols['unsensitive_self']+=1
            sample=prepared(r)
            if sample is None:continue
            q,snip,answers=sample
            cols['valid']+=1;valid[u]+=1
            topics[r['topic_query']]+=1
            cols['valid_updated']+=int(r['updated']=='True')
            cols['exact_answer_in_snip']+=int(normal(answers[0])in normal(snip))
            cols['exact_query_in_snip']+=int(normal(q)in normal(snip))
            shared[normal(q)].add(u)
            preference[normal(r['preference'])].add(u)
            related[normal(snip)].add(u)
            quality0.update(quality(answers,q,r['preference'],snip))
    data=dict(counts=dict(cols),users=len(people),usable=len(valid),
        depth={k:sum(n>=k for n in valid.values())for k in (4,8,12,16,20,24,32)},
        repeats={key:dict(texts=len(items),shared=sum(len(t)>1 for t in items.values()))for key,items in
            [('query',shared),('preference',preference),('snippet',related)]},
        stats={k:v/cols['valid']for k,v in quality0.items()})
    print('v2',data,flush=True)
    save(OUT/'v2_topics.csv',[dict(topic=t,count=v)for t,v in topics.most_common()])
    return data
def three():
    assert sha(THREE)=='bfd7ce61d41e7e3442626c550ca500d5ed62eb2e6f2e94d9a6581f9cb676a061'
    counts=defaultdict(Counter);ids=defaultdict(Counter)
    cols='user_query groundtruth_preference supporting_history reference_example golden_response inferior_response tool_call judge_prompt'.split()
    with THREE.open(encoding='utf-8-sig')as f:
        for r in csv.DictReader(f):
            t=r['task_type'];ids[t][r['persona_id']]+=1
            counts[t].update({k:int(bool(r[k].strip()))for k in cols})
            for k in ('golden_response','tool_call','reference_example'):
                counts[t][k+'_structured']+=int(bool(r[k].strip())and isinstance(parse(r[k]),(dict,list)))
    rows=[dict(task=t,total=sum(ids[t].values()),nusers=len(ids[t]),depth8=sum(a>=8 for a in ids[t].values()),**p)
          for t,p in counts.items()]
    save(OUT/'v3_inventory.csv',rows)
    return dict(tasks=len(rows),examples=sum(r['total']for r in rows),users=len(set.union(*(set(u)for u in ids.values()))),
          with_tool=sum(v['tool_call']for v in rows))
if __name__=='__main__':
    value=dict(v2=two(),v3=three())
    (OUT/'summary.json').write_text(json.dumps(value,indent=2))
    print('verified v3',value['v3'])

