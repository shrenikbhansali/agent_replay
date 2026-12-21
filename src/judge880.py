"""Binary feedback is defined only for enrolled practice actions."""
import sqlite3,sys,os
import new878 as source
import grade712 as scorer
from new878 import sha,load,OUT,LOCK
def feedback(cycle,attempts):
    assert cycle in ('one','two')and set(attempts)=={v['key']for v in source.questions(cycle)}
    tag=cycle+'_truth'
    path=OUT/(tag+'.json')
    assert sha(path)==load(LOCK)['files'][tag]
    expected=load(path)
    assert len(expected)==len(attempts)
    pairs={}
    for z in expected:
        k=z['key']
        assert len(attempts[k])==4 and k not in pairs
        pairs[k]=[int(scorer.check(p,z)[1]['joint'])for p in attempts[k]]
    assert pairs.keys()==attempts.keys()
    return pairs
