"""Length sensitivity (note 110) after XNLI validation. No new estimates on paid grades."""
import sys,zipfile,io,csv
from collections import defaultdict
import numpy as np
import xn
from xn import ROOT, digest,load,restore,save,stamp
import stats_io as out

SEED=110117
BASE=xn.BASE/'length'
PLAN=ROOT/'notes/110_length.md'
LAUNCH=BASE/'launch.json'
RESULT=BASE/'measured.json'
REPORT=out.RES/'length'
CODE=('length_stage.py','length_worker.py','xn_worker.py','xn.py','sent.py','lmcore.py')
BATCH=32
WIDTH=512

def name(sid):return f'length_{sid}'
def path(task):return BASE/f'inputs_{task}.npz'
def codes():return {n:digest(ROOT/'src'/n) for n in CODE}

def checked():
    main=load(xn.FINISHED)
    assert main['commit']==digest(xn.COMMIT) and main['changed']==0
    assert main['views']==digest(xn.BASE/'views.npz')
    assert digest(xn.PREP)==load(xn.SETUP)['prep']
    xn.check_plan()
    return digest(xn.FINISHED)


def pick(task,baseline):
    short=np.flatnonzero(baseline['raw']>xn.WIDTH)
    assert len(short)==[5351,3575][task]
    controls=np.random.default_rng([SEED,task]).choice(np.flatnonzero(baseline['raw']<=xn.WIDTH),512,replace=False)
    return np.concatenate([short,controls]),len(short)


def complete():
    assert digest(xn.RAW)==xn.SHA
    tables=defaultdict(list)
    with zipfile.ZipFile(xn.RAW) as f:
        data=f.open('XNLI-1.0/xnli.test.tsv')
        rows=csv.DictReader(io.TextIOWrapper(data,encoding='utf-8'),delimiter='\t',quoting=csv.QUOTE_NONE)
        for row in rows:
            if row['language'] in xn.LANGS:
                pair=[' '.join(row[k].split()) for k in ('sentence1','sentence2')]
                tables[row['language']].append(pair)
    return [tables[lang][j] for lang in xn.LANGS for j in xn.indices()]


def prepare():
    from transformers import AutoTokenizer
    valid=checked()
    BASE.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    original=load(xn.PREP)
    for f,h in original['files'].items():assert digest(ROOT/'models'/'olmo1'/f)==h
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo1'),local_files_only=True,trust_remote_code=False)
    assert tok.is_fast
    pairs=complete()
    specs={}
    for task in (0,1):
        z=xn.inputs(task);idx,count=pick(task,z)
        frame=original['prompt'][str(task)]
        assert z['letters'].tolist()==frame['letters']
        text=[frame['start']+pairs[i][0]+frame['separator']+pairs[i][1]+frame['end'] for i in idx]
        sequences=tok(text,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
        n=len(idx)
        ids=np.zeros((2*n,WIDTH),np.int32)
        lens=np.concatenate([z['lens'][idx],z['raw'][idx]])
        ids[:n,:xn.WIDTH]=z['x'][idx]
        for j,v in enumerate(sequences):
            assert len(v)==lens[n+j]<=WIDTH
            ids[n+j,:len(v)]=v
            short=iter(v)
            # Both fields are retained as prefixes. Every old token has a
            # matching ordered occurrence in the newly restored sequence.
            assert all(token in short for token in ids[j,:lens[j]])
        assert np.all(lens[:count]==xn.WIDTH)
        assert np.all(lens[n:n+count]>xn.WIDTH)
        np.testing.assert_array_equal(ids[count:n],ids[n+count:])
        assert len(np.unique(idx))==n
        h=save(path(task),x=ids,lens=lens,letters=z['letters'],idx=idx,lang=z['lang'][idx])
        specs[str(task)]=dict(file=h,n=n,short=count,token_count=int(lens.sum()),max=int(lens.max()))
        print(specs[str(task)])
    print(stamp(LAUNCH,dict(plan=digest(PLAN),predecessor=valid,code=codes(),models=original['models'],inputs=specs)))


def config():
    cfg=load(LAUNCH)
    assert cfg['predecessor']==checked() and cfg['code']==codes() and cfg['plan']==digest(PLAN)
    assert cfg['models']==load(xn.PREP)['models']
    return cfg


def collect():
    cfg=config()
    snapshot=restore(xn.BASE/'views.npz',load(xn.FINISHED)['views'])
    records={};variants={};receipts=[];counts=[];transitions=[]
    for sid in range(6):
        task=sid%2
        z=restore(path(task),cfg['inputs'][str(task)]['file'])
        valid=pick(task,xn.inputs(task))
        np.testing.assert_array_equal(valid[0],z['idx'])
        cut=valid[1];idx=z['idx'];n=len(idx)
        assert n==cut+512
        orig=snapshot[f'bit{sid}']
        target=xn.labels(task)[idx]
        roots=[p for p in (ROOT/'runs').glob(name(sid)+'_*') if (p/'done.json').is_file()]
        assert len(roots)==1
        root=roots[0]
        ans=load(root/'done.json')
        assert ans['launch']==digest(LAUNCH) and ans['sid']==sid and root.name==f"{name(sid)}_{ans['job']}"
        assert xn.gpu(sid) in ans['gpu'].lower()
        assert load(root/'hashes.json')=={**cfg['code'],PLAN.name:digest(PLAN)}
        assert all(digest(root/f)==v for f,v in ans['files'].items())
        records[sid]=dict(root=root.name,done=digest(root/'done.json'))
        raw=restore(root/'scores.npz')
        partial=orig.copy();full=orig.copy()
        for slot in range(3):
            score=raw['x'+str(slot)]
            assert score.shape==(2*n,len(xn.LABELS[task])) and np.isfinite(score).all()
            arg=score.argmax(1)
            mask=arg!=np.tile(target,2)
            ref=orig[slot,idx]
            full[slot,idx[:cut]]=mask[n:n+cut]
            partial[slot,idx[:cut]]=mask[:cut]
            event=ans['events'][slot]
            assert event['slot']==slot and event['n']==len(score)
            assert event['slots']==BATCH*((2*n+BATCH-1)//BATCH)
            assert event['tokens']==int(z['lens'].sum())
            control=raw['y'+str(slot)]
            anchor=raw['pos'+str(slot)]
            assert anchor.tolist()==list(range(2*BATCH-1,-1,-1))
            diff=control.argmax(1)!=arg[anchor]
            flip=(control.argmax(1)!=np.tile(target,2)[anchor])!=mask[anchor]
            receipts.append(dict(**xn.identifier(sid),run=root.name,**event,
                controlled=int(len(anchor)),flips=int(diff.sum()),grades=int(flip.sum()),
                maxdiff=float(np.max(abs(control-score[anchor]))),loads=ans['loads'][slot]['elapsed'],
                wall=ans['wall'] if slot==0 else 0.,peak=ans['peak']))
            for subset,keep in [('short',np.arange(n)<cut),('controls',np.arange(n)>=cut)]:
                for lid,lang in enumerate(xn.LANGS+['all']):
                    rows=keep&(z['lang']==lid) if lang!='all' else keep
                    counts.append(dict(**xn.identifier(sid),slot=slot,subset=subset,lang=lang,n=int(rows.sum()),
                        shape=int(((ref!=mask[:n])&rows).sum()),pred=int(((arg[:n]!=arg[n:])&rows).sum()),
                        length=int(((mask[:n]!=mask[n:])&rows).sum()),cross=int(((ref!=mask[n:])&rows).sum()),
                        orig=int(ref[rows].sum()),same=int(mask[:n][rows].sum()),full=int(mask[n:][rows].sum())))
        for var,table in [('original',orig),('shape',partial),('complete',full)]:
            variants[f'{var}_{sid}']=table
            for lid,lang in enumerate(xn.LANGS+['all']):
                sel=(slice(lid*5000,(lid+1)*5000) if lang!='all' else slice(None))
                Y=table[0,sel]
                for i in (1,2):
                    X=table[i,sel]
                    t=int((Y&~X).sum())
                    u=int((~Y&X).sum())
                    transitions.append(dict(**xn.identifier(sid),variant=var,lang=lang,side=i,n=len(X),
                                               m=int(Y.sum()),older=int(X.sum()),t=t,u=u,gain=u-t))
        print('measured',sid,'changed across shapes',int((orig!=partial).sum()),
                         'changed restoring lengths',int((partial!=full).sum()))
    files={}
    for label,rows in [('measurements',receipts),('sensitivity',counts),('transitions',transitions)]:
        out.write(f'length/{label}.csv',rows);files[label]=digest(REPORT/(label+'.csv'))
    saved=save(BASE/'variants.npz',**variants)
    print(stamp(RESULT,dict(launch=digest(LAUNCH),records=records,files=files,views=saved,
                  flips=sum(v['grades'] for v in receipts))))


if __name__=='__main__':
    {'prepare':prepare,'collect':collect}[sys.argv[1]]()

