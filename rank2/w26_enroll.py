"""Structure-only WMT26 enrollment. All grade and score fields are used as masks."""
from collections import defaultdict,Counter
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
import json,os
from rank2.w26_stage import ROOT,sha,inspect,obj,good,dataset,PIN,save
from rank2.mt_enroll import hid,norm,groups,Row
from rank2.mt_data import metadata

SCREEN=ROOT/'rank2/evidence/w26_stage.json'
MANIFEST=ROOT/'rank2/evidence/w26_enroll.json'
SALT='acl-ranking-wmt26-0'
ROSTER=sorted('867652 869543 869546 869552 870859 871400 871401 872328 873002 876271 gemini gemma gemma4_no_thinking qwen qwen36_no_thinking xcomet_xl_no_ref xcomet_xxl_no_ref'.split())
CORE=['eng_Latn~arz_Arab','eng_Latn~ind_Latn','eng_Latn~tha_Thai','zho_Hans~jpn_Jpan']

def part(g):
    return 'select' if hid(SALT+g)[0]<'8' else 'assess'

def design():
    z=json.loads(SCREEN.read_text())
    assert z['pin']==PIN and z['code']==sha(ROOT/'rank2/w26_stage.py')
    roster=sorted(k for k,d in z['models'].items() if d['reference'] is False and
        all(k in x['judges'] for x in z['panels'].values()))
    assert roster==ROSTER
    assert sorted(k for k,d in z['panels'].items() if set(d['fully_rated'])==set(d['all']))==CORE
    return z

@dataclass(frozen=True)
class Item:
    group:str
    slot_hash:str
    screens:int
    triples:int
    pairs:int
    separated:int
    same_output:int
    blanks:int
    labels:int
    raters:tuple
    prior_doc:bool
    legacy:Row

def masks():
    a=design()
    t,models,systems=inspect()
    old,g,s=metadata()
    olds={r.source for p in old for r in p.rows};docs={r.doc for p in old for r in p.rows}
    panels=defaultdict(dict)
    total=Counter()
    cols=['item_id','src','hyps','ground_truth__record']
    for r,(item,x) in enumerate(dataset(t,cols)):
        _,src,tgt,domain,doc,index=item
        name=src+'~'+tgt;total[name]+=1
        slots=sorted(a['panels'][name]['all'])
        translations=obj(x['hyps'])
        assert set(slots)==systems.intersection(translations)
        items=set(slots)
        truth=obj(x['ground_truth__record'])
        assert len(truth)<=1
        if not truth:continue
        exposure=Counter();same=blanks=nt=npairs=0
        co=set()
        annotators=[];mask=[]
        for scr in truth[0]['screens']:
            y=scr['task2_pred']
            scored=sorted(k for k,v in y.items() if k in items and good(v))
            exposure.update(scored)
            sid=scr['annotator_id']
            if scored:annotators.append(hid(str(sid)))
            nt+=int(len(scored)==3)
            npairs+=int(len(scored)>=2)
            co.update((a,b) for i,a in enumerate(scored) for b in scored[i+1:])
            mask.append(scored)
        # Handle only fully observed machine menus. No outcome information at either stage.
        if set(exposure)!=items:continue
        srcid=hid(norm(x['src']))
        assert srcid not in olds and norm(x['src'])
        docid=hid('|'.join(['wmt26',src,domain,doc]))
        short={'eng':'en','ces':'cs','zho':'zh'}[src.split('_')[0]]
        prior=any(hid('|'.join([yr,short,domain,doc])) in docs for yr in ['wmt23','wmt24','wmt25'])
        count=sum(1 for k in slots if not translations[k].strip())
        duplicates=len(slots)-len(set(norm(translations[k]) for k in slots))
        row=Row(r,srcid,docid,domain,bool(count),duplicates)
        key=hid(x['item_id'])
        assert key not in panels[name]
        panels[name][key]=Item(name,hid(json.dumps(mask)),len(mask),nt,npairs,len(co),
            duplicates,count,sum(exposure.values()),tuple(annotators),prior,row)
    assert all(total[k]==v['n'] for k,v in a['panels'].items())
    assert len(panels)==21
    p=[SimpleNamespace(rows=[i.legacy for i in r.values()]) for r in panels.values()]
    linked=groups(p)
    return a,panels,linked

def details(values,linked):
    group=Counter(linked[x.legacy.doc] for i,x in values)
    return dict(rows=len(values),components=len(group),docs=len({x.legacy.doc for i,x in values}),
        prior_documents=sum(x.prior_doc for i,x in values),max_size=max(group.values(),default=0),
        screens=sum(x.screens for i,x in values),triples=sum(x.triples for i,x in values),
        pairs=sum(x.pairs for i,x in values),edges=sum(x.separated for i,x in values),
        duplicate_slots=sum(x.same_output for i,x in values),blanks=sum(x.blanks for i,x in values),
        blank_rows=sum(x.blanks>0 for i,x in values),ratings=sum(x.labels for i,x in values),
        domains=dict(Counter(x.legacy.domain for i,x in values)),
        fingerprint=hid(repr([(i,x.slot_hash,linked[x.legacy.doc],x.legacy.source) for i,x in values])))

def report(a,panels,linked):
    z=dict(screen=sha(SCREEN),pin=PIN,code=sha(Path(__file__)),salt=SALT,core=CORE,roster=ROSTER,panels={})
    for k,q in sorted(panels.items()):
        d=a['panels'][k]
        assert len(q)==d['rated'][str(len(d['all']))]
        stats=dict(core=k in CORE,systems=sorted(d['all']),n=len(q))
        ids=[]
        for partname in ['select','assess']:
            v=[(i,x) for i,x in q.items() if part(linked[x.legacy.doc])==partname]
            stats[partname]=details(v,linked)
            ids.append({i for _,x in v for i in x.raters})
        stats['raters']=[len(x) for x in ids];stats['shared_raters']=len(set.intersection(*ids))
        z['panels'][k]=stats
    z['components']=len(set(linked.values()))
    z['core_components']=len({linked[x.legacy.doc] for k in CORE for x in panels[k].values()})
    return z

def check_enrollment():
    a,p,l=masks()
    ref=json.loads(MANIFEST.read_text())
    assert ref['design']==report(a,p,l)
    return a,p,l

if __name__=='__main__':
    z=report(*masks())
    for k,p in z['panels'].items():
        print(k,p['n'],len(p['systems']),*[tuple(p[x][y] for y in ['components','rows','prior_documents','triples']) for x in ['select','assess']],flush=True)
    save(Path(os.environ['RANK_PRIVATE'])/MANIFEST.name,dict(job=os.environ['SLURM_JOB_ID'],design=z))
    print('PASS',z['components'],z['core_components'])
