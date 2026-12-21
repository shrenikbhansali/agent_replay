"""Support audit only. No redistribution of the source or modified records."""
from pathlib import Path
from cl_delta import ROOT,sha
import json
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
def date(f):return datetime.strptime(f.stem[9:],'%B_%d_%Y').date()
def norm(s):return ' '.join(s.lower().strip().rstrip('.?').split())
def stat(idx):
    for k,rec in idx.items():
        def distinct(t):
            return Counter(len({r[t]for r in vs if r[t]})for vs in rec.values())
        print(k,len(rec),'time windows per key',Counter(map(len,rec.values())))
        print('distinct answers',distinct('a'),'open',distinct('full'),'different windows',distinct('when'),'distinct questions',distinct('q'))
        print('three distinct answers, one wording',sum(len({r['a']for r in vs if r['a']})>=3 and len({r['q']for r in vs})==1 for vs in rec.values()))
def scan():
    p=ROOT/'external/cl-code/amazon-science--evolveQA'
    meta=json.load(open(str(p)+'.json'));assert meta['commit']=='2deea4042935b44b06c19c6dfed19ce25d928887'
    for category in ['aws','azure']:
        idx={k:defaultdict(list)for k in ['id','topic','q']};n=0
        print(category)
        for f in sorted((p/'evolveQA-benchmark'/category).glob('*.json'),key=date):
            raw=f.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==meta['materialized'][str(f.relative_to(p))]
            for r in json.loads(raw):
                v=r['different_qa_variants'].get('mcq_variant')
                question=r['different_qa_variants'].get('open_ended_qa')
                if not question:continue
                try:a=norm(v['options'][v['gold_answer_option']])
                except (TypeError,KeyError):a=''
                row=dict(id=r['question_id'],date=str(date(f)),when=r['recent_answer_date'],q=norm(question['question']),
                         a=a,full=norm(question['gold_answer']),topic=tuple(norm(r.get(k+'_name',''))for k in ('entity','concept','attribute')))
                for k in idx:idx[k][row[k]].append(row)
                n+=1
        print(n,'rows');stat(idx)
if __name__=='__main__':scan()
