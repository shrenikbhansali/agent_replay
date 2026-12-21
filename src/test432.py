"""Check published features, eligibility, accounting and all token lengths before training."""
from model432 import WAYS, ROOT,FOLDS,SEEDS,study,load,contexts,learnset,proposals,tokenize,files,sha
from pair423 import make
from transformers import AutoTokenizer
from collections import Counter
def run(k,way):
    a=study('7','D',k,way);b=load(k,way)
    assert all(make(t['eq'])==t['pair']for t in b.ms.values())
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo7'),local_files_only=True,trust_remote_code=False)
    for tag in FOLDS:
        t=contexts(b,tag)
        if tag!='full':
            db={b.W[u]['db']for u in t.A}
            assert all(b.W[u]['db']not in db for u in t.V)
        def stats(rows):
            z=tokenize(tok,rows)
            return len(z),max(len(p)+len(r)for u,p,r in z)
        for v in 'DM':
            rows,q=learnset(study('7',v,k,way),b,t,tag)
            print(k,tag,'practice',v,stats(rows),len(q),flush=True)
        for v in 'DMX':
            print(k,tag,'score',v,stats(proposals(b,t,v)),flush=True)
if __name__=='__main__':
    for way in WAYS:
        for k in SEEDS:run(k,way)
    print('ok')

