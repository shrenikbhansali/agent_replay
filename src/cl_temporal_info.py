"""Support and integrity only, no answer models. No raw conversation content emitted."""
from pathlib import Path
from cl_delta import ROOT,sha
from collections import defaultdict,Counter
import re,json,statistics as st
D=ROOT/'external/cl-data'
def chrono():
    k=D/'chronos'/'knowledge.jsonl'
    a=k.with_name('c1_qa.jsonl')
    assert sha(k)=='a2dda00a5e82c13ccfd51c9be2797eb32b6ec93101a69457d8aa5382d8c02517'
    z=[json.loads(l)for l in k.read_text().splitlines()]
    qs=[json.loads(l)for l in a.read_text().splitlines()]
    assert len(z)==len(qs)==513
    tag=defaultdict(list)
    name=defaultdict(set)
    objects=defaultdict(set)
    timestamps=defaultdict(set)
    issues=Counter()
    for x,q in zip(z,qs):
        issues['source']+=x['source']!=q['source'];issues['answer']+=x['object']!=q['answer']
        issues['no_date']+=x['timestamp']not in q['question']
        issues['implicit']+=x['subject'].casefold()not in q['question'].casefold()
        t=x['subject'],x['relation']
        tag[t].append(x)
        name[t[0]].add(t[1])
        objects[x['object']].add(t);timestamps[t,x['timestamp']].add(x['object'])
    print('Chronos counts',issues)
    print('keys',len(tag),'subjects',len(name),'overlapping objects',sum(len(v)>1 for v in objects.values()),'duplicate time conflict',sum(len(v)>1 for v in timestamps.values()))
    print('group sizes',Counter(len(v)for v in tag.values()),'unique objects',Counter(len({x['object']for x in v})for v in tag.values()))
    print('repeated subjects',Counter(len(v)for v in name.values()),'top relations',Counter(t[1]for t in tag).most_common(8))
    out=Counter()
    for t,vals in tag.items():
        v=sorted(vals,key=lambda x:x['timestamp'])
        if len({x['object']for x in v})<=1:continue
        out['2+']+=1
        out['unique']+=len({x['timestamp']for x in v})==len(v)
        out['short']+=max(len(x['object'].split())for x in v)<=8
        out['repeat_then_change']+=v[0]['object']==v[1]['object']and v[0]['object']!=v[-1]['object']
    print(out)
def longmem():
    p=D/'longmem/longmemeval_oracle.json'
    assert sha(p)=='821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c'
    z=json.loads(p.read_text())
    print('LongMemEval',len(z),Counter(x['question_type']for x in z))
    lengths=Counter();updates=Counter();support=Counter();words=[]
    for x in z:
        if 'update'not in x['question_type']:continue
        a=str(x['answer']).strip().lower()
        conv=x['haystack_sessions'];dates=x['haystack_dates']
        assert len(conv)==len(dates)
        lengths[len(conv)]+=1
        updates['unknown']+=x['question_id'].endswith('_abs')
        users=[' '.join(y['content'].lower()for y in c if y['role']=='user')for c in conv]
        words.extend(map(lambda t:len(t.split()),users))
        latest=dates.index(max(dates))
        updates['last contains']+=a in users[latest]
        updates['short span']+=len(a.split())<=6
        updates['any']+=any(a in u for u in users)
        updates['earlier']+=any(a in u for i,u in enumerate(users)if i!=latest)
        support[sum(t.get('has_answer',False)for c in conv for t in c if t['role']=='user')]+=1
    print('update sessions',lengths,'user turns with markers',support,'words median',st.median(words),'counts',updates)
if __name__=='__main__':chrono();longmem()
