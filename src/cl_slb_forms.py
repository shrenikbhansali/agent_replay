"""Serving-side text forms. Template audit on the published instructions alone."""
from pathlib import Path
from collections import Counter
import json,re,hashlib
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'external/cl-code/Infini-AI-Lab--ServeLearnBench/dataset/data'
DEST=ROOT/'results/cl/retail'
def serving(tier):
    assert tier in ('l1','l2','l3')
    with (DATA/('retail_'+tier)/'serving.jsonl').open()as f:
        return [json.loads(line)['instruction']for line in f]
def redacted(q):
    text=re.sub(r'#W\d+','[order]',q)
    text=re.sub(r'(credit_card|gift_card|paypal)_\d+',r'[\1]',text)
    text=re.sub(r'\b\d{8,}\b','ID',text)
    return text
def screen():
    counts=Counter();out=[]
    seen=set()
    for tier in ('l1','l2','l3'):
        x=serving(tier)
        v=json.load(open(DEST/'screen.json'))[tier]
        assert hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==v['serving']
        for a in x:
            q=redacted(a.split('writes:\n"',1)[1][:-1])
            pre=' '.join(re.sub('[^a-zA-Z ]','',q.lower()).split())[:15]
            found=set(re.findall(r'\b(credit_card|gift_card|paypal)\b',q))
            n=q.count('ID')
            counts[(tier,tuple(sorted(found)),n)]+=1
            if pre not in seen:
                seen.add(pre)
                out.append(tier+' '+q[:155]+(' … '+q[-115:]if len(q)>155 else ''))
    (DEST/'serving_forms.txt').write_text('\n'.join(out)+'\n')
    print('checked',len(out),len(counts))
    for key,n in counts.most_common():print(key,n)
if __name__=='__main__':screen()
