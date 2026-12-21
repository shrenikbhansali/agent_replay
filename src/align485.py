"""Hard-coded two-table, identifier-alignment baseline. Read the visible exemplars and schema only."""
from board469 import ROOT,DOC,load,read,sha,write
from pathlib import Path
from collections import Counter
import os,re
OUT=ROOT/'results/program/485'
LOCK=OUT/'binder.json'
def files():
    return {p.name:sha(p)for p in [Path(__file__),ROOT/'notes/485_pre.md',DOC,ROOT/'src/board469.py']}
def translate(prompt):
    support,ask=prompt.split('\n\nCurrent task:\n')
    annotated=[line[5:]for line in support.splitlines() if line.startswith('SQL: ')]
    source=[line.split('IDs of ',1)[1].split(' ',1)[0]for line in support.splitlines()if line.startswith('Question: List the IDs of ')]
    assert len(annotated)==len(source)==3
    subject,events=ask.split('Schema:\n')[1].splitlines()[:2]
    def cols(s):return s.split('(')[0],[q.split()[0]for q in s.split('(')[1].split(')')[0].split(', ')]
    sub,fields=cols(subject);act,event=cols(events)
    assert len(fields)==3 and len(event)==7 and fields[0]in event
    question=ask.rsplit('Question: ',1)[1].splitlines()[0]
    assert 'Harbor report' in question
    token=re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')
    variants=[[m[0]for m in token.finditer(q)]for q in annotated]
    if len(set(map(len,variants)))!=1:return None
    mapping={}
    for j,parts in enumerate(zip(*variants)):
        if len(set(parts))==1:continue
        if list(parts)==source:t=sub
        elif all(x.endswith('_id')for x in parts):
            t=fields[0] if all(s.startswith(x[:-3])for x,s in zip(parts,source))else event[0]
        elif all(x.endswith('_code')for x in parts):t=event[4]
        elif j>0 and variants[0][j-1].upper()in {'FROM','JOIN'}:t=act
        else:t=event[5]
        if mapping.setdefault(parts[0],t)!=t:return None
    return token.sub(lambda m:mapping.get(m[0],m[0]),annotated[0])
def run():
    z=load();reg={};errors=Counter()
    for u,row in z['rows'].items():
        q=row['prompt'];question=q.rsplit('Question: ',1)[1].splitlines()[0]
        if 'Harbor report'not in question:continue
        try:reg[u]=translate(q)
        except (IndexError,AssertionError,ValueError)as e:
            reg[u]=None;errors[type(e).__name__]+=1
    assert len(reg)==480
    print('binder',len(reg),len(set(reg.values())),sum(v is None for v in reg.values()),errors)
    print('locked',write(LOCK,dict(programs=reg,files=files())))
if __name__=='__main__':
    os.umask(0o077);run()
