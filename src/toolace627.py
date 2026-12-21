"""Audit only the four released Agent-Dice training index files against ToolACE."""
import sqlite3,ast,re,json,collections,itertools,unicodedata,sys,time,os
from trace499 import ROOT,Path,hx,sha,put
OUT=ROOT/'results/program/627'
SOURCE=ROOT/'external/cl-data/toolace/data.json'
CARD=ROOT/'external/cl-data/Team-ACE--ToolACE.json'
CODE=ROOT/'external/cl-code/Wuzheng02--Agent-Dice'
SHARDS=[CODE/'Data/tooluse_data/split_subsets'/('subset_'+str(i)+'_train.json')for i in range(4)]
EVAL=CODE/'Code/test_loop_tooluse.py'
DOC=ROOT/'notes/627_pre.md'
def read(p):
    with open(p,encoding='utf8')as f:return json.load(f)
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in [Path(__file__),DOC,SOURCE,CARD,EVAL,*SHARDS]}
def records():
    meta=read(CARD)
    assert meta['rev']=='6bda777c88d21e5a204703c1ee45597a8fa4f734'and meta['card']['license']=='apache-2.0'
    f,=[k for k in meta['files']if k['rfilename']=='data.json']
    assert f['size']==SOURCE.stat().st_size and f['lfs']['sha256']==sha(SOURCE)
    entries=[read(x)for x in SHARDS]
    keys=[r['id']for a in entries for r in a]
    assert len(set(keys))==len(keys)==8398 and min(keys)>=0
    source=read(SOURCE);assert max(keys)<len(source)
    safe={i:source[i]for i in keys}
    del source
    return [[dict(i=r['id'],tools=r['tools'],x=safe[r['id']])for r in a]for a in entries]
def inspect():
    data=records()
    for group in data:
        print('stats',len(group),collections.Counter((x['x']['conversations'][0]['from'],x['x']['conversations'][1]['from'])for x in group).most_common(6))
        v=group[0];print('visible',len(v['tools']),v['x']['system'][:220],v['x']['system'][-140:])
        print('shape',re.sub('[a-zA-Z0-9_]+','x',v['x']['conversations'][1]['value'])[:160])
if __name__=='__main__':
    os.umask(0o077);inspect()
