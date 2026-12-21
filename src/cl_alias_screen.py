"""Count supported MASSIVE-English intents and aligned test examples."""
from massive_data import data,SHA
from cl_delta import ROOT,fp
from collections import Counter,defaultdict
import unicodedata,json
POOL=ROOT/'results/cl/alias_feed'
def norm(t):return ''.join(a for a in unicodedata.normalize('NFKC',t).casefold()if a.isalnum())
def population():
    allrows={k:x for k,x in data({'en-US','es-ES'})}
    en=allrows['en-US'];es={int(v['id']):v for v in allrows['es-ES']}
    by=defaultdict(set)
    for x in en:by[norm(x['utt'])].add(x['intent'])
    assert set(x['partition']for x in en)=={'train','dev','test'}
    m=defaultdict(lambda:defaultdict(list))
    ignored=Counter();used=set();other=set()
    for split in ('train','dev','test'):
        for x in en:
            if x['partition']!=split:continue
            j=int(x['id']);v=es.get(j);q=x['utt'];name=norm(q)
            if not name or len(by[name])>1:ignored['ambiguous']+=1;continue
            if name in used:ignored['overlap']+=1;continue
            if '\n'in q or len(q)>250:ignored['format']+=1;continue
            used.add(name)
            if v and v['partition']==split and v['intent']==x['intent']and norm(v['utt'])not in other and '\n' not in v['utt'] and len(v['utt'])<=300:
                b=v['utt'];other.add(norm(b))
            else:b=None
            m[x['intent']][split].append(dict(j=j,en=q,es=b))
    print(len(en),len(es),dict(ignored),len(m),len(used),flush=True)
    return m
if __name__=='__main__':
    m=population();POOL.mkdir(exist_ok=True,parents=True)
    for i,(k,q)in enumerate(sorted(m.items(),key=lambda v:(-len(v[1]['train']),v[0]))):
        print(i+1,k,*(len(q[s])for s in ('train','dev','test')),sum(bool(x['es'])for x in q['test']))
    for j,n,t in [(60,12,12),(96,16,16),(100,16,20),(128,16,24),(160,24,32),(200,32,40)]:
        print(j,n,t,sum(len(q['train'])>=j and len(q['dev'])>=n and len(q['test'])>=t for q in m.values()))
    p=POOL/'inventory.json'
    if p.exists():assert fp(json.loads(p.read_text()))==fp(m)
    else:p.write_text(json.dumps(m,ensure_ascii=False))
    print('sha',SHA,fp(m))

