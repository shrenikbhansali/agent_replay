"""Extract preference-change metadata for a short, licensed development benchmark."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,json,hashlib,re,sys
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'external/cl-data/horizon'
OUT=F/'evolved.jsonl'
def extract():
    sys.path.insert(0,str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    d=json.loads((F.parent/'stellalisy--HorizonBench.json').read_text())
    source={x['rfilename']:x for x in d['files']}
    count=Counter()
    for p in sorted((F/'benchmark').glob('*.parquet')):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==source[str(p.relative_to(F))]['lfs']['sha256']
        for b in pq.ParquetFile(p).iter_batches(batch_size=24,use_threads=False):
            for x in b.to_pylist():
                count['input']+=1
                if not x['has_evolved']:continue
                count['evolved']+=1
                if not x['distractor_letter']:continue
                count['has_distractor']+=1
                age=json.loads(x['preference_evolution'])
                opt=json.loads(x['options'])
                v={o['letter']:str(o['value'])for o in opt}
                y,z=(v[i]for i in (x['distractor_letter'],x['correct_letter']))
                if len(set(v.values()))<5 or len(opt)!=5:continue
                count['distinct_options']+=1
                if not age:continue
                matched=[k for k in age['original_attributes'] if str(age['original_attributes'][k])==y and str(age['current_attributes'].get(k))==z]
                if len(matched)!=1:continue
                count['uniquely_identified']+=1
                key=matched[0]
                if key not in age['changed_attributes']:continue
                count['changed']+=1
                conv=x['conversation']
                ask=conv.strip().split('\nUser: ')[-1].strip()
                if not ask or len(ask)>3000:continue
                count['end_user_question']+=1
                yield dict(id=x['id'],uid=x['user_id'],domain=x['preference_domain'],generator=x['generator'],
                      attribute=key,before=y,after=z,time=age['evolution_history'],original=age['original_attributes'],
                      changes=age['changed_attributes'],question=ask,options=opt)
    print('counts',dict(count))
def read():return [json.loads(l)for l in OUT.open(encoding='utf-8')]
if __name__=='__main__':
    rows=list(extract());OUT.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n'for r in rows))
    print('rows',len(rows),hashlib.sha256(OUT.read_bytes()).hexdigest(),'unique ids',len({r['id'] for r in rows}))
    for k in ['uid','domain','attribute','generator','before','after']:
        c=Counter(x[k]for x in rows)
        print(k,len(c),c.most_common(6),np.percentile(list(c.values()),[0,5,25,50,75,95,100]))
    for k in ['question','before','after']:
        print('length',k,np.percentile([len(x[k])for x in rows],[0,5,25,50,75,95,100]))
    print('option sizes',np.percentile([sum(len(j['option'])for j in x['options'])for x in rows],[0,5,25,50,75,95,100]))
    for y in [1,2,3,4,5,6,7,8,9,10]:
        print('support',y,'users',sum(n>=y for n in Counter(x['uid']for x in rows).values()),
              'domains',sum(n>=y for n in Counter(x['domain']for x in rows).values()))
    for terms in [('uid','domain'),('uid','attribute'),('uid','domain','attribute'),('domain','attribute')]:
        c=Counter(tuple(x[t] for t in terms)for x in rows)
        print(terms,'unique',len(c),'count with multiplicity >1',sum(n>1 for n in c.values()))
    print('support by domain',Counter(x['domain']for x in rows).most_common(28))
