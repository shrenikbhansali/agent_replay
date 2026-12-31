"""MIST25. Check prompt-group support and the numeric answer contract. No performance."""
from pathlib import Path
from collections import Counter,defaultdict
import os,re,json
from rank2.mt_enroll import ROOT,sha,hid
from rank2.decision import save
from rank2.mist_stage import FILES,REVISION,checked_digest,records,RUBRICS,judge_key
CACHE=ROOT/'.bench/rank2/mist25'
MANIFEST=ROOT/'rank2/evidence/mist_enroll.json'
STRICT=re.compile(r'[1-7]')
SCALAR=re.compile(r'[1-7](?:\.0+)?')
PRIMARY={'oeg':'instruction_following','xlsum':'faithfulness'}
CLEAN=sorted('CommandR7B DeepSeek-V3 GPT-4.1 Mistral-Medium Qwen2.5-7B'.split())

def sources():
    z={k:checked_digest(CACHE/k,*v) for k,v in FILES.items()}
    a=json.loads((CACHE/'structure.json').read_text())
    design=json.loads((CACHE/'index.json').read_text())
    assert a['revision']==REVISION
    assert all(a[task]['rows']==len(design[task]) for task in RUBRICS)
    return z,a,design

def split(task,rows):
    bylanguage=defaultdict(dict)
    for x in rows:bylanguage[x['language']][x['item_id']]=x['component']
    groups=sorted({x['component'] for x in rows})
    assert len(groups)==dict(oeg=46,xlsum=163)[task]
    # Balance globally on components, use the first outcome-blind permutation
    # giving each 18-item language at least seven examples on both sides.
    for seed in range(100000):
        salt=f'acl-ranking-mist25-{task}-{seed}'
        idx=sorted(groups,key=lambda k:hid(salt+' '+k))
        sel=set(idx[:len(groups)//2])
        counts={language:sum(k in sel for k in v.values()) for language,v in bylanguage.items()}
        if task=='oeg' or all(7<=n<=11 for n in counts.values()):break
    else:raise RuntimeError('Could not balance')
    if task=='oeg':assert set(counts.values())=={23}
    return {'salt':salt,'select':counts,'n':len(groups),'commit':hid(json.dumps(sorted(sel)))},sel

def screen(task,rows,shape):
    plan,sel=split(task,rows)
    ids={judge_key(task,dim,x['item_id'],x['system']):(dim,x['item_id']) for x in rows for dim in RUBRICS[task]}
    assert len(ids)==len(rows)*len(RUBRICS[task])
    out={};full=[]
    for j in shape['judge_support']['files']:
        data=records(CACHE/f'data/submissions_judge_{task}/{j}.json')
        seen=set();mask=[]
        for r in data:
            k=r['taskid']
            if k not in ids:continue
            dim,item=ids[k]
            assert k not in seen;seen.add(k)
            text=r['answer'].strip()
            ok=bool(STRICT.fullmatch(text));num=bool(SCALAR.fullmatch(text))
            stop=(r.get('tokens') or {}).get('finish_reason')=='stop'
            mask.append((dim,item,ok,num,stop))
        assert seen==set(ids)
        if all(r[-1] for r in mask):full.append(j)
        z={}
        for dim in RUBRICS[task]:
            v=[r for r in mask if r[0]==dim]
            assert len(v)==len(rows)
            z[dim]=dict(strict_missing=sum(not r[2] for r in v),
                bad_menus=len({r[1] for r in v if not r[2]}),
                scalar_missing=sum(not r[3] for r in v),
                unfinished=sum(not r[4] for r in v),
                strict_unfinished=sum(r[2] and not r[4] for r in v))
        z['mask']=hid(repr(mask))
        out[j]=z
    return dict(split=plan,judges=out,all_stop=sorted(full),structure=shape)

def header():
    return dict(revision=REVISION,source=sha(ROOT/'rank2/mist_stage.py'),code=sha(Path(__file__)),
        index=sha(CACHE/'index.json'),structure=sha(CACHE/'structure.json'))
def main():
    dg,a,idx=sources()
    p={k:screen(k,idx[k],a[k]) for k in RUBRICS}
    full=sorted(set.intersection(*(set(q['all_stop']) for q in p.values())))
    assert full==CLEAN
    for k,w in p.items():
        print(k,w['split']['salt'],w['split']['n'],len(w['all_stop']))
        for j,x in w['judges'].items():
            print(j,*[x[d]['strict_missing'] for d in RUBRICS[k]],x[PRIMARY[k]]['scalar_missing'])
    save(Path(os.environ['RANK_PRIVATE'])/MANIFEST.name,dict(job=os.environ['SLURM_JOB_ID'],header=header(),
        files=dg,panels=p,complete=full))
    print('PASS',len(full))
if __name__=='__main__':main()
