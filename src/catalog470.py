"""Count candidates by public instruction features and previously approved programs only."""
import agent_signals
from board462 import bank,ROOT,public,sha,read
from pathlib import Path
from refresh import normalize
from collections import Counter
from align468 import code,OPS
import re,os,hashlib
CUES={
'ge':r'at least|no less than',
'distinct':r'different|distinct|unique|without duplicates',
'group':r'for each|each|per|every',
'high':r'descending|highest|largest|greatest|most|maximum|longest|biggest|latest|oldest|youngest',
'avg':r'average|mean',
'count':r'how many|number of|count',
'order':r'ascending|alphabetical|alphabetically|ordered|sorted|in order|order by|increasing',
'gt':r'more than|greater than|larger than|over|higher than|after',
'lt':r'less than|fewer than|before|below|under|smaller than|lower than',
'sum':r'total|sum|combined',
'both':r'both|either|and also',
'neg':r'not|without|never|no|none|except|neither|excluding|but not',
'like':r'contain|contains|containing|start with|starts with|starting with|end with|ending with|ends with|begin|begins|beginning with',
'low':r'lowest|least|smallest|minimum|shortest|earliest|cheapest',
'limit':r'top|first|last|best',
'date':r'year|years|time|day|days|date|month|months',
'names':r'names|name',
'all':r'all',
}
def features(q):
    a=normalize(q)
    return [k for k,v in CUES.items() if re.search(r'\b(?:'+v+r')\b',a)]
def words(y):
    _,t=code(y)
    return {op for x,op in zip(t,OPS)if x}|{op for op in ('>=','<=','>','<')if op in y}
def run():
    a,b=bank();p=public();w=p['work'];dev=p['dev']
    t={k:features(w[k]['q'])for k in list(a)+dev}
    for label in CUES:
        bankids=[u for u in a if label in t[u]]
        devs=[u for u in dev if label in t[u]]
        op=Counter(x for u in bankids for x in words(a[u][1]))
        print(label,len(bankids),len({b[u]for u in bankids}),len(devs),len({w[u]['db']for u in devs}),op.most_common(4))
if __name__=='__main__':run()
