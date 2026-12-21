"""Read-only nearest-example memory. The bank contains only accepted responses."""
import re,math
from collections import Counter,defaultdict
from solver_data import hashid,OUT
def program_path(src,mode,seed=250,split='init'):
    return OUT/f'bank_{split}_{src}_{seed}_{mode}.json'
def features(q):
    parts=re.findall(r"[a-z]+|[\d.,]*\d+|[%$]",q.lower())
    words=['#'if s[-1].isdigit()else s for s in parts]
    return Counter(words+[l+' '+r for l,r in zip(words,words[1:])])

class Index:
    def __init__(self,entries):
        self.samples=entries
        self.count=len(entries)
        assert self.count>=2
        self.docs={}
        self.inv=defaultdict(list)
        for i,d in enumerate(entries):
            tokens=features(d['q'])
            self.docs[i]=tokens
            for k in tokens:self.inv[k].append(i)
        self.length=[sum(v.values())for v in self.docs.values()]
        mean=sum(self.length)/self.count
        self.norm=[1.2*(.25+.75*v/mean)for v in self.length]
        self.idf={k:math.log((1.+self.count)/(.5+len(v)))for k,v in self.inv.items()}
    def retrieve(self,q,k=2,skip=(),role=None):
        scores=defaultdict(float)
        for w in features(q):
            for j in self.inv.get(w,()):
                tf=self.docs[j][w]
                scores[j]+=self.idf[w]*(2.2*tf)/(tf+self.norm[j])
        ids=[j for j,x in enumerate(self.samples)if x['uid']not in skip and (role is None or x['tool']==role)]
        ranked=sorted(ids,key=lambda j:(-scores[j],j))
        asked=ranked[:k]
        return [self.samples[j] for j in asked]
    def chats(self,q,k=2):
        return [(t['q'],t['text'])for t in self.retrieve(q,k)]

