"""Unpaired authentic choices with neutral simulated preferences."""
from cl_personas_pairs import TOPICS
from cl_personas import *
from itertools import combinations
from cl_delta import roll
SAFE=TOPICS|set('tech technology restaurants shopping education home fitness transport gardening transportation outdoors games hobbies cars decor work animals exercise culture career language design automotive recreation literature languages reading learning media writing style drinks coffee'.split())
BLOCK=re.compile(r'\b(?:medical|health|therapy|diabetes|cancer|allerg\w*|medication|asthma|injury|trauma|pregnan\w*|diagnos\w*|religio\w*|politic\w*|treatment|mental|insurance|addiction|legal|surgery|clinical|bank|invest\w*|alcohol|adverse|private|loan|court|weapon\w*|firearm\w*|sex(?:ual)?|disability|divorce|mourning|pregnancy|illness)\b',re.I)
UNSAFE=re.compile(r'<\||\|>|\[INST\]|###|\b(?:question|response|request|answer|assistant|customer|note|memory|instruction)s?\s*:|https?://|[\w.+-]+@\w+\.|\d{5,}',re.I)
def tidy(x):return ' '.join(x.split())
def candidates():
    assert sha(TWO)=='62abb042f529818a22be4ced84b683364f000af68608008c20186527740276d6'
    with TWO.open(encoding='utf-8-sig')as f:
        for j,r in enumerate(csv.DictReader(f)):
            if normal(r['pref_type'])!='neutral_preferences'or r['updated']!='False':continue
            result=prepared(r)
            if result is None:continue
            q,snip,aa=result
            yield dict(idx=j,user=r['persona_id'],question=tidy(q),snippet=tidy(snip),options=[tidy(v)for v in aa],
                       topic=normal(r['topic_query']),note=tidy(r['preference']))
def reject(obj):
    q=normal(obj['question']);note=normal(obj['note']);answers=[normal(a)for a in obj['options']]
    if obj['topic']not in SAFE:return 'topic'
    if not 5<=len(note.split())<=42 or len(q.split())>100 or max(len(a.split())for a in answers)>150:return 'length'
    text=' \n '.join([q,note,*answers])
    if BLOCK.search(text):return 'filter'
    if UNSAFE.search(text):return 'format'
    if note in q or any(x in note or x in q for x in answers):return 'literal'
    if any(overlap(tokens(a),tokens(b))>=.9 for a,b in combinations(answers,2)):return 'duplicates'
    return ''
def select():
    options=[];exclusions=Counter()
    for v in candidates():
        bad=reject(v)
        if bad:exclusions[bad]+=1
        else:options.append(v)
    order=sorted(options,key=lambda z:fp(['213 once',z['idx']]))
    used=set();result=[]
    for v in order:
        codes={'p_'+v['user']}|{normal(x)for x in [v['question'],v['snippet'],v['note'],*v['options']]}
        if len(codes)!=8 or used&codes:exclusions['repetition']+=1;continue
        used.update(codes)
        result.append(v)
    return result,exclusions
def audit():
    selected,c=select()
    print('eligible',len(selected),'removed',dict(c),flush=True)
    assert len({x['user']for x in selected})==len(selected)
    acc=Counter();features=defaultdict(list);topics=Counter()
    for j,r in enumerate(selected):
        aa=r['options'];q=r['question'];p=r['note']
        topics[r['topic']]+=1
        acc.update(quality(aa,q,p,r['snippet']))
        wrong=selected[j-1]
        acc['wrong_note']+=fractional([overlap(tokens(a),tokens(wrong['note']))for a in aa])
        features['note'].append(len(p.split()))
        features['question'].append(len(q.split()))
        features['answers'].extend(len(a.split())for a in aa)
        features['snippet'].append(len(r['snippet'].split()))
        acc['literal']+=int(normal(p)in normal(aa[0]))
        acc['query_as_note']+=int(normal(q)in normal(p))
    data=dict(eligible=len(selected),excluded=dict(c),panel=fp([x['idx']for x in selected]),
              lengths={k:dict(median=statistics.median(v),min=min(v),max=max(v),avg=statistics.mean(v))for k,v in features.items()},
              stats={k:v/len(selected)for k,v in acc.items()},topics=dict(topics))
    (OUT/'native.json').write_text(json.dumps(data,indent=2))
    print('checked',data['panel'],data['stats'],flush=True)
if __name__=='__main__':audit()
