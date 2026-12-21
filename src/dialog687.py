"""Inventory of service choice and argument binding in the native training portion of SGD."""
import sqlite3,os,sys,ast,json,hashlib,collections,functools,itertools,re
from trace499 import ROOT,Path,hx,sha,put,norm
DIR=ROOT/'external/cl-code'
BASE=DIR/'google-research-datasets--dstc8-schema-guided-dialogue'
DB=BASE.with_suffix('.json')
REV='e852981ae34990f4358979625854259302feaa78'
DOC=ROOT/'notes/687_pre.md'
OUT=ROOT/'results/program/687'
SRC={'CPT4DST':'thu-coai--CPT4DST/mytrain.py','TaSL':'WoodScene--TaSL/utils/dataset_order.py','RoS':'WoodScene--RoS/utils/dataset_order.py'}
OTHERS=['thu-coai--CPT4DST/'+s for s in ('data/SGD.py','utils/dataloader.py','baseline_scripts/run_t5_replay.sh')]
def pins():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in [Path(__file__),DOC,DB,BASE/'LICENSE.txt',ROOT/'src/trace499.py']+[DIR/q for q in list(SRC.values())+OTHERS]}
def load(p):return json.loads(p.read_bytes())
def read(name):
    assert re.fullmatch(r'train/(schema|dialogues_[0-9]{3})\.json',name)
    db=load(DB);assert db['commit']==REV
    raw=(BASE/name).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==db['materialized'][name]
    return json.loads(raw)
def orders():
    data={}
    for tag,filename in SRC.items():
        table={}
        for n in ast.walk(ast.parse((DIR/filename).read_bytes())):
            if not isinstance(n,ast.If):continue
            cond=n.test
            if not isinstance(cond,ast.Compare)or len(cond.ops)!=1 or not isinstance(cond.ops[0],ast.Eq):continue
            if ast.unparse(cond.left)not in ('hparams.dataset_order','dataset_id'):continue
            i=ast.literal_eval(cond.comparators[0])
            if i not in range(1,6):continue
            xs=[ast.literal_eval(z.value)for z in n.body if isinstance(z,ast.Assign)and ast.unparse(z.targets[0])=='dataset_order']
            assert len(xs)==1 and len(xs[0])==len(set(xs[0]))==15
            names=[ast.literal_eval(x)[0]for x in xs[0]]
            assert all(re.fullmatch(r'sgd_[a-z]+_[0-9]+',x)for x in names)
            assert str(i)not in table
            table[str(i)]=[x[4:]for x in names]
        assert len(table)==5
        data[tag]=table
    return data
@functools.lru_cache(None)
def schema():
    return {r['service_name'].lower():r for r in read('train/schema.json')}
def projection():
    return {k:[q for q in v if q in schema()]for k,v in orders()['CPT4DST'].items()}
def dialogues():
    seen=set()
    for j in range(1,128):
        for d in read('train/dialogues_%03d.json'%j):
            assert d['dialogue_id']not in seen
            seen.add(d['dialogue_id'])
            yield d
    assert len(seen)==16142
def calls(d):
    [src]=d['services'];s=src.lower()
    defs={x['name']:x for x in schema()[s]['intents']}
    history=[];n=0
    for i,t in enumerate(d['turns']):
        pairs=[f for f in t['frames']if 'service_call'in f]
        for f in pairs:
            assert f['service']==src and t['speaker']=='SYSTEM'and history[-1][0]=='USER'
            c=f['service_call'];method=c['method'];args=c['parameters']
            assert method in defs
            entry=defs[method];need=set(entry['required_slots']);allowed=need|set(entry['optional_slots'])
            valid=set(k['name']for k in schema()[s]['slots'])
            yield dict(id=d['dialogue_id'],turn=i,source=s,method=method,parameters=args,required=sorted(need-set(args)),
              extra=sorted(set(args)-allowed),unknown=sorted(set(args)-valid),first=int(n==0),
              unique=int(len(pairs)==1),nontransactional=int(not entry['is_transactional']),prefix=tuple(history))
            n+=1
        history.append((t['speaker'],t['utterance']))
def key(x):return hx([(a,norm(b))for a,b in x['prefix']])
def collisions(rows):
    bucket=collections.defaultdict(list)
    for x in rows:bucket[key(x)].append(x)
    stats=dict(n=len(rows),strings=len(bucket))
    for field in ('source','method','parameters'):
        groups=[ys for ys in bucket.values()if len({hx(x[field])for x in ys})>1]
        stats[field]=dict(groups=len(groups),n=sum(map(len,groups)))
    return stats
def census():
    scripts=orders();projection_=projection();domains=set(projection_['1']);allnames=set(scripts['CPT4DST']['1'])
    assert len(domains)==8 and len(allnames)==15
    assert all(set(seq)==allnames for w in scripts.values()for seq in w.values())
    counts=collections.Counter();rows=collections.defaultdict(list)
    for d in dialogues():
        if len(d['services'])!=1:continue
        s=d['services'][0].lower();counts[s]+=1
        rows[s].extend(calls(d))
    aggregate={}
    for s,q in sorted(schema().items()):
        items=rows[s];front=[r for r in items if r['first']]
        aggregate[s]=dict(standard=int(s in domains),n=counts[s],calls=len(items),first=len(front),distinct=len({key(x)for x in front}),
            nontransactional=sum(x['nontransactional']for x in front),required=sum(bool(x['required'])for x in items),
            extra=sum(bool(x['extra'])for x in items),unknown=sum(bool(x['unknown'])for x in items),multiple=sum(not x['unique']for x in items),
            methods={t['name']:dict(total=sum(x['method']==t['name']for x in items),first=sum(x['method']==t['name']for x in front))
                       for t in q['intents']})
    totals={}
    for label,subset in [('published',sorted(domains)),('all',sorted(schema()))]:
        items=[x for s in subset for x in rows[s]]
        methods=collections.defaultdict(list)
        for s in subset:
            for entry in schema()[s]['intents']:methods[entry['name']].append(s)
        front=[x for x in items if x['first']]
        totals[label]=dict(single=sum(counts[s]for s in subset),all=collisions(items),first=collisions(front),skills=len(methods),
              reused={k:v for k,v in methods.items()if len(v)>1},hash=hx(items))
    return dict(rev=REV,training=16142,services=aggregate,scripts=scripts,match={s:v==scripts['CPT4DST']for s,v in scripts.items()},
                projected=projection_,omitted=sorted(allnames-domains),totals=totals)
def main():
    z=census()
    print(z['match'],z['totals'])
    print('verified',put(OUT/'census.json',dict(job=os.environ['SLURM_JOB_ID'],pins=pins(),result=z)))
if __name__=='__main__':
    os.umask(0o077);main()
