"""Release-preserving conversion of expert MQM annotations. Prediction never reads the gold side."""
from collections import defaultdict,Counter
import gzip,hashlib,json,re
import numpy as np
from rubric_data import ROOT,digest,prompt_key

DATA=ROOT/'external/wmt-v1'
SPLITS=('23ende','23zhen','24ende','24enes','24jazh')
PAIRS={'23':[('NLLB_Greedy','NLLB_MBR_BLEU'),('NLLB_Greedy','GPT4-5shot')],'24':[('GPT-4','Claude-3.5')]}


def cleaned(s):
    return s.replace('<v>','').replace('</v>','')


def text_input(x):
    return ('Assess this translation from '+x['lang'][:2]+' into '+x['lang'][2:]+'.\nSource:\n'+x['source']+
            '\nTranslation:\n'+x['target']+'\nError assessment:')


def load_inputs(split):
    src=DATA/split/'inputs.jsonl.gz'
    assert digest(src)==json.loads((src.parent/'manifest.json').read_text())[src.name]
    with gzip.open(src,'rt') as f:return [json.loads(line) for line in f]


def labels(split):
    src=DATA/split/'gold.npz'
    assert digest(src)==json.loads((src.parent/'manifest.json').read_text())[src.name]
    with np.load(src,allow_pickle=False) as a:return {k:a[k] for k in a.files}


def raw(name):
    year,lang='20'+name[:2],name[2:]
    path='generalMT'+year+'/'+('' if year=='2024' else lang+'/')+'mqm_generalMT'+year+'_'+lang+'.tsv'
    p=ROOT/'external/wmt'/path
    pin=json.loads((ROOT/'env/wmt.json').read_text())['files'][path]
    assert pin['sha256']==digest(p)
    audit=Counter();table=defaultdict(list)
    with p.open() as fp:
        next(fp)
        for line in fp:
            fields=line.rstrip('\n').split('\t')
            assert 9<=len(fields)<=10
            system,doc,i,j,r,s,t,c,se=fields[:9]
            if system.lower().startswith('ref'):
                audit['ref_line']+=1;continue
            se=se.lower()
            assert se in ('neutral','no-error','hotw-test','minor','major','critical'),se
            if se=='hotw-test':audit['diagnostic_span']+=1;continue
            if not r.strip():audit['empty_judge_span']+=1;continue
            source=c.lower().strip().startswith('source')
            audit['source_issue_span']+=int(source)
            table[system,doc,i].append((r,cleaned(s),cleaned(t),int(not source and se in ('major','critical')),
               int(not source and se in ('minor','major','critical'))))
    rows=[]
    by=defaultdict(set)
    for (sys,doc,i),a in sorted(table.items()):
        rs,s,t,major,anyerr=zip(*a)
        if any(len(set(u))>1 for u in (rs,s,t)):
            audit['inconsistent_output']+=1
            continue
        if not s[0].strip():
            audit['missing_source']+=1;continue
        for v in (s[0],t[0]):assert '<v>' not in v and '</v>' not in v
        g=prompt_key(s[0])
        uid=name+'.'+hashlib.sha256(json.dumps([doc,i]).encode()).hexdigest()[:24]
        by[uid].add(g)
        rows.append((dict(lang=lang,system=sys,uid=uid,group=g,source=s[0],target=t[0],
                          doc=hashlib.sha256(doc.encode()).hexdigest()[:24]),
                     (max(major),max(anyerr)),rs[0]))
    audit['source_mismatch_units']=sum(len(groups)>1 for groups in by.values())
    assert len(set((x['uid'],x['system']) for x,_,_ in rows))==len(rows)
    print(name,'rows',len(rows),'unique sources',len(by),'systems',len(set(x['system'] for x,_,_ in rows)),dict(audit))
    return rows


def pair_idx(rows,m0,m1):
    d=[{x['uid']:i for i,x in enumerate(rows) if x['system']==m} for m in (m0,m1)]
    common=sorted(d[0].keys()&d[1].keys())
    a,b=np.array([[d[0][k],d[1][k]] for k in common]).T
    keep=np.array([rows[i]['source']==rows[j]['source'] for i,j in zip(a,b)])
    return a[keep],b[keep],len(a)-int(keep.sum())


def save(split,rows):
    dest=DATA/split
    dest.mkdir(exist_ok=True,parents=True)
    x,y,r=zip(*rows)
    y=np.array(y,dtype=np.int64);r=np.array(r)
    if (dest/'manifest.json').exists():
        assert list(x)==load_inputs(split) and np.array_equal(y,labels(split)['y']) and np.array_equal(r,labels(split)['rater'])
        return
    body=''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in x).encode()
    (dest/'inputs.jsonl.gz').write_bytes(gzip.compress(body,mtime=0))
    np.savez_compressed(dest/'gold.npz',y=y,rater=r)
    (dest/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in dest.iterdir()},indent=2)+'\n')


def main():
    future=set()
    for split in SPLITS:
        rec=raw(split)
        future.update(x['group'] for x,_,_ in rec)
        save(split,rec)
        rows=load_inputs(split)
        y=labels(split)
        for old,new in PAIRS[split[:2]]:
            i,j,dropped=pair_idx(rows,old,new)
            eq=np.array([rows[p]['target']==rows[q]['target'] for p,q in zip(i,j)])
            a,b=y['y'][i,0],y['y'][j,0]
            print(' ',old,new,'n=',len(i),'dropped mismatches',dropped,'equal strings',int(eq.sum()),
                  'discordant identical',int((eq&(a!=b)).sum()),'same rater',int((y['rater'][i]==y['rater'][j]).sum()),
                  'severe pair',np.bincount(2*a+b,minlength=4),'net/regression',round(float((b-a).mean()),4),
                  round(float((b>a).mean()),4))
    rows=raw('22ende')+raw('22zhen')
    train=[v for v in rows if v[0]['group'] not in future]
    print('train',len(train),'excluded overlaps',len(rows)-len(train),'rates',np.array([y for _,y,_ in train]).mean(0))
    save('train',train)


if __name__=='__main__':main()
