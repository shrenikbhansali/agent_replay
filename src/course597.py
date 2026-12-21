"""Release one paired utterance per usable training game. Keep semantic diagnostics out of the packets."""
import sqlite3,sys,os,time,re,collections,functools,math
import library594 as lib
from library594 import ROOT,Path,put,hx,sha,load,lang,policy,wording,lessons,panel,own,src,t,NS,audit
OUT=ROOT/'results/program/597'
DOC=ROOT/'notes/597_pre.md'
LOCK=OUT/'verified.json'
FIT=('W','D','T','U','G')
ALL=('B',)+FIT
SEED=10597
def pins():
    return dict(identity=lib.pins(),materials=sha(Path(__file__)),spec=sha(DOC),lib=sha(lib.LOCK))
def scene(obs):
    before,marker,goal=obs.partition(lessons.PREFIX)
    assert marker and goal.strip() and lessons.PREFIX not in goal
    places=sorted(set(map(policy.noun,policy.visible(before))))
    assert places and all(s and s.isalpha()for s in places)
    return places
def example(row,d,b):
    p=lib.bind(row,b)
    if not p:return None
    x=row['steps'][0]['obs']
    assert policy.mission(x)==d['template']==row['goal']and row['case']==d['id']
    return dict(key=row['case'],human=lessons.human(d),template=row['goal'],places=scene(x),call=lib.emit(p))
def packet(records,desc,bank):
    return [p for r in records if(p:=example(r,desc[r['case']],bank))is not None]
def acquire():
    start=time.monotonic();sig=pins()
    groups,desc=audit.enrolled()
    bank=lib.verified()
    _,past=audit.verified()
    packets={};counts={}
    for ch in ('initial','demo','7U','7G','1U','1G'):
        hist,refs=audit.actions(ch)
        assert past['history'][ch]==dict(refs=refs,histories=hx(hist))
        if ch=='initial':
            assert set(r['case']for r in hist)==set(map(hx,groups['warm']))
            stages=[hist]
        else:
            by={g['case']:g for g in hist}
            assert set(by)==set(map(hx,groups['acquire']))
            stages=[[by[hx(k)]for k in src.frame.requests('home','I',i)]for i in range(1,7)]
        packets[ch]=[packet(rows,desc,bank)for rows in stages]
        counts[ch]=[len(rows)for rows in packets[ch]]
        assert sum(counts[ch])==load(lib.LOCK)['audit'][ch]['warm']['available']
        print('source',ch,counts[ch],flush=True)
    protected={hx(k)for k in groups['probe']}
    assert not {z['key']for blocks in packets.values()for batch in blocks for z in batch}&protected
    prompts=[]
    with lang.live_language('0')('home',groups['probe'])as env:
        for offset,block in lang.core.slices(groups['probe'],'home'):
            states=env.start(block)
            for k,(goal,x)in zip(block,states):
                assert goal==lessons.human(desc[hx(k)])
                assert x['score']==0 and not x['end']
                prompts.append(dict(key=hx(k),q=goal,places=scene(x['obs']),reset=hx(x)))
            env.finish()
            print('reset',len(prompts),flush=True)
    assert len(prompts)==len(protected)==120 and sig==pins()
    print('locked',put(LOCK,dict(pins=sig,pack=put(OUT/'train.json',packets),public=put(OUT/'requests.json',prompts),
               job=os.environ['SLURM_JOB_ID'],n=len(prompts),counts=counts,seconds=time.monotonic()-start)))
def verified():
    sig=load(LOCK);assert sig['pins']==pins()and sig['pack']==sha(OUT/'train.json')
    return lib.verified(),load(OUT/'train.json')
def evaluation():
    sig=load(LOCK);assert sig['pins']==pins()and sha(OUT/'requests.json')==sig['public']
    seq=load(OUT/'requests.json')
    assert set(seq[0])=={'key','q','places','reset'} and len(seq)==sig['n']
    return seq
def training(bank,m,v):
    assert m in ('olmo1','olmo7')and v in ALL
    pair='template' if v=='T'else 'human'
    course=bank['initial']
    if v not in ('W','B'):course=course+bank['demo'if v in 'DT'else m[-1]+v]
    blocks=[[dict(key=x['key'],q=x[pair],places=x['places'],call=x['call'])for x in part]for part in course]
    assert len(set(r['key']for g in blocks for r in g))==sum(map(len,blocks))
    return blocks
@functools.lru_cache(maxsize=4096)
def lexical(q):
    words=re.findall('[a-z0-9]+',q.lower())
    z=' '.join(words)
    return frozenset(words),frozenset(z[i:i+3]for i in range(len(z)-2))
def neighbors(q,store,k=3):
    def sim(a,b):return len(a&b)/max(1,len(a|b))
    vectors=lexical(q)
    def rank(x):return -sum(sim(a,b)for a,b in zip(vectors,lexical(x['q']))),hx([SEED,x['key']])
    return sorted(store,key=rank)[:k]
def message(x,library,near=()):
    intro=('You control a robot in a household game. Translate the request to one available routine, the object '
           'it acts on and the destination. Use the game names, even if the request uses other wording. '
           'For looking at an object in light, the destination is the lamp to switch on. For putting a pair '
           'of objects in a place, the routine must handle two objects. Include any change of temperature or '
           'cleaning required by the request. The robot searches automatically. Ignore instance numbers.\n'
           'Available routines:\n'+'\n'.join(sorted(library))+
           '\nPublic game names: '+', '.join(sorted(lib.vocabulary()))+
           '\nUse this exact syntax on one line, without commentary: routine | object | destination')
    if near:
        intro+='\nEarlier examples:\n'+'\n'.join('Request: '+r['q']+'\nCall: '+r['call']for r in near)
    return intro+'\nVisible places: '+', '.join(x['places'])+'\nRequest: '+x['q']+'\nCall:'
def draw(keys,size,step,kind):
    assert keys or not size
    result=[]
    for cycle in range(math.ceil(size/max(1,len(keys)))):
        result.extend(sorted(keys,key=lambda k:hx([SEED,'example',step,kind,cycle,k])))
    return result[:size]
def schedule(blocks,step):
    fresh=[x['key']for x in blocks[step]]
    old=sorted([x['key']for g in blocks[:step]for x in g],key=lambda k:hx([SEED,'previous',k]))[:256]
    n=0 if not old else 32 if fresh else 128
    chosen=draw(fresh,128-n,step,'fresh')+draw(old,n,step,'replay')
    table=collections.Counter(chosen)
    assert len(chosen)==128 and len(table)==min(128-n,len(fresh))+min(n,len(old))
    order=[]
    for epoch in range(2):
        items=[chosen[j]for j in sorted(range(128),key=lambda j:hx([SEED,'order',step,epoch,j]))]
        order.extend(items[j:j+8]for j in range(0,len(items),8))
    assert len(order)==32 and all(len(x)==8 for x in order)
    return order,dict(fresh=len(fresh),prior=len(old),slots=len(chosen),old=n,unique=len(table),max_repetition=max(table.values()))
if __name__=='__main__':
    os.umask(0o077);acquire()
