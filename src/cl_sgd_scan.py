"""Read the training split of the pinned Schema-Guided Dialogue corpus. No inference."""
from cl_delta import ROOT,sha,fp
import hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from cl_delta_report import save,DEST
from cl_world import norm
FOLDER=ROOT/'external/cl-code/google-research-datasets--dstc8-schema-guided-dialogue'
REV='e852981ae34990f4358979625854259302feaa78'
OKDOM=('Hotels','Restaurants','Buses','Flights','Travel','Events','Weather','Homes','RentalCars','Movies','Media','Music')
def read(file,db):
    src=(FOLDER/file).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(src)).encode()+b'\0'+src).hexdigest()==db['materialized'][file]
    return json.loads(src)
def extract(split='train',audit=None):
    assert split=='train'
    db=json.loads(FOLDER.with_suffix('.json').read_text())
    assert db['commit']==REV
    schemas={v['service_name']:v for v in read(split+'/schema.json',db)}
    allowed={s:{a['name']for a in v['intents']if not a['is_transactional']}for s,v in schemas.items()}
    c=audit if audit is not None else Counter()
    for key in sorted(db['materialized']):
        if not (key.startswith(split+'/dialogues_') and key.endswith('.json')):continue
        c['files']+=1
        for d in read(key,db):
            c['dialogs']+=1
            results={}
            turns=d['turns']
            for j,t in enumerate(turns):
                if t['speaker']!='SYSTEM':continue
                for f in t['frames']:
                    s=f['service']
                    if s.split('_')[0]not in OKDOM:continue
                    if 'service_call'in f:
                        if f['service_call']['method']in allowed[s]and f.get('service_results'):
                            results[s]=f['service_call'],f['service_results']
                        else:results.pop(s,None)
                    if s not in results or j+2>=len(turns):continue
                    call,rows=results[s]
                    offer={v['slot']:str(v['canonical_values'][0])for v in f['actions'] if v['act']=='OFFER'and len(v['canonical_values'])==1}
                    if not offer:continue
                    c['offer']+=1
                    u,r=turns[j+1:j+3]
                    if u['speaker']!='USER'or r['speaker']!='SYSTEM':continue
                    if len(u['frames'])!=1 or u['frames'][0]['service']!=s:continue
                    a=u['frames'][0]['actions']
                    if len(a)!=1 or a[0]['act']!='REQUEST':continue
                    c['request']+=1
                    asked=a[0]['slot']
                    if 'phone' in asked or 'address'in asked or asked in offer or asked in call['parameters']:continue
                    replies=[str(v['canonical_values'][0])for g in r['frames'] if g['service']==s for v in g['actions']
                             if v['act']=='INFORM'and v['slot']==asked and len(v['canonical_values'])==1]
                    if len(replies)!=1:continue
                    y=replies[0]
                    c['answer']+=1
                    hits=[i for i,z in enumerate(rows)if all(str(z.get(k))==v for k,v in offer.items())]
                    if len(hits)!=1:continue
                    i=hits[0];z=rows[i]
                    if str(z.get(asked))!=y:continue
                    c['matched']+=1
                    fields={k:str(v)for k,v in z.items()if 'phone'not in k and 'address'not in k and k not in offer and k not in call['parameters']}
                    if asked not in fields or not y or y in ('?','None'):continue
                    def mask(a):return {k:str(v)for k,v in a.items()if 'phone'not in k and 'address'not in k}
                    yield dict(id=d['dialogue_id']+'#'+str(j),s=s,x=t['utterance'],q=u['utterance'],k=asked,y=y,offer=mask(offer),method=call['method'],
                           params=mask(call['parameters']),i=i,records=[mask(w)for w in rows],row=mask(z),fields=fields)
def stats():
    c=Counter();rows=list(extract(audit=c))
    print(c,fp(rows))
    print('eligible',len(rows),'distinct',len({norm(r['q'])for r in rows}),'ambiguous',sum(list(r['fields'].values()).count(r['y'])>=2 for r in rows))
    bins=defaultdict(list)
    for r in rows:bins[r['s'],r['k']].append(r)
    report=[]
    for (s,k),v in sorted(bins.items()):
        b=dict(service=s,field=k,n=len(v),distinct=len({norm(t['q']) for t in v}),
           values=len({t['y']for t in v}),ambiguous=sum(list(t['fields'].values()).count(t['y'])>=2 for t in v),
           multi=sum(len(t['records'])>=2 for t in v),alt=sum(any(w.get(k,t['y'])!=t['y']for w in t['records'])for t in v),
           nonfirst=sum(t['i']>0 for t in v))
        report.append(b)
        if len(v)>=20:print(*b.values())
    print('domains',Counter(t['s']for t in rows))
    path=DEST/'sgd';path.mkdir(exist_ok=True)
    save(path/'census.csv',report)
    path.joinpath('eligible.json').write_text(json.dumps(rows,ensure_ascii=False))
    print('data',sha(path/'eligible.json'))
if __name__=='__main__':stats()
