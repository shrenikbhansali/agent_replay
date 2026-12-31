"""Freeze WMT26 validity masks from public texts, with no grade or score access."""
from pathlib import Path
from collections import Counter
import numpy as np
import os,json
from rank2 import translation_filter as tf
from rank2.w26_enroll import check_enrollment,CORE,part,MANIFEST
from rank2.w26_stage import inspect,dataset,obj
from rank2.mt_enroll import hid,ROOT,sha
from rank2.identity_data import LOCK,DIR
from rank2.decision import save
OUTPUT=DIR/'w26_filter.json'
MODES=['blank','format','conservative','allow_msa','strict']
def main():
    f=tf.TranslationFilter.from_path()
    # These two targets were absent in the WMT24/25 development filters.
    labels={s.removeprefix('__label__') for s in f.model.get_labels()}
    for k in CORE:
        tag=k.split('~')[-1]
        assert tag in labels,tag
        tf._TARGETS.setdefault(tag.lower(),tag)
        assert tf.target_label(tag)==tag
    a,p,link=check_enrollment()
    t,_,_=inspect()
    masks={k:[] for k in CORE}
    ids={k:[] for k in CORE};langs={k:Counter() for k in CORE}
    for item,x in dataset(t,['item_id','src','hyps']):
        _,src,tgt,_,_,_=item;k=src+'~'+tgt
        if k not in masks:continue
        i=hid(x['item_id'])
        if part(link[p[k][i].legacy.doc])!='assess':continue
        choices=sorted(a['panels'][k]['all'])
        translations=obj(x['hyps'])
        obs=f.inspect(x['src'],[translations[h] for h in choices],tgt)
        assert obs.target_label==tgt
        row=np.column_stack([obs.mask('conservative',allow_msa=True) if m=='allow_msa'
            else obs.mask(m) for m in MODES])
        ids[k].append(i);masks[k].append(row)
        langs[k].update(s.label for s in obs.slots if s.label is not None)
    stats={}
    for k,q in masks.items():
        q=masks[k]=np.stack(q)
        stats[k]=dict(ids=hid(repr(ids[k])),n=len(q),slots=int(q[:,:,0].size),
            excluded=(~q).sum((0,1)).tolist(),fallback=(~q.any(1)).sum(0).tolist(),
            missing_rows=int((~q[:,:,0]).any(1).sum()),languages=dict(langs[k].most_common(12)))
        assert stats[k]['n']==json.loads(LOCK['w26'].read_text())['panels']['w26/'+k]['future']['n']
        print(k,len(q),stats[k]['excluded'])
    output=Path(os.environ['RANK_PRIVATE'])
    q=output/'w26_masks.npz'
    np.savez(q,**masks)
    save(output/OUTPUT.name,dict(job=os.environ['SLURM_JOB_ID'],panels=stats,mode=MODES,
        code=sha(Path(__file__)),model=sha(ROOT/'rank2/translation_filter.py'),
        enrollment=sha(MANIFEST),masks=sha(q)))
    print('PASS',len(stats))
def read(b):
    z=json.loads(OUTPUT.read_text())
    assert z['code']==sha(Path(__file__)) and z['model']==sha(ROOT/'rank2/translation_filter.py')
    assert z['enrollment']==sha(MANIFEST) and z['mode']==MODES
    k=b.name.split('/')[-1]
    assert z['panels'][k]['ids']==hid(repr(b.ids.tolist()))
    q=ROOT/'.bench/rank2'/z['job']/'w26_masks.npz'
    assert sha(q)==z['masks']
    with np.load(q) as blob:masks=blob[k]
    assert masks.shape==(*b.scores.shape[:2],len(MODES))
    return {m:masks[:,:,i] for i,m in enumerate(MODES)}
if __name__=='__main__':main()
