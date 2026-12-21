"""Score conditional histories for fixed decoders using only the number of imperfect visits."""
from cl_visit_eval import *
import cl_speak_report as hard
from cl_calls_report import rates
from visit_codes import histogram,space,savings,converse
from pathlib import Path
DIR=PANEL/'codes'
def direct(doc,s,h,pub,seq):
    info=loads(doc/'complete.json')
    test=fetch(s,'test')
    assert sha(doc/'answers.json')==info['answers']and info['prompts']==fp([q['prompt']for q in test])
    r=loads(doc/'answers.json')
    val=defaultdict(list)
    true=fetch(s,'truth')['initial'][h]
    for q,w,ids in zip(test,r['words'],r['ids']):
        if q['cohort']!='primary':continue
        i=q['user']
        gold=call(q,pub['schema'],true[i][q['tool']])
        v=rates(q,pub['schema'],w,info['eos']not in ids,gold)[1]['correct']
        val[i].append(v)
    assert len(val)==B and all(len(v)==64 for v in val.values())
    loss=np.array([64-sum(val[i])for i in range(B)])[seq[0]]
    return {'mistakes':loss,'flawless':loss==0}

def collect(m,seeds,label,speak):
    out=DIR/(m+label);t0=time.monotonic()
    manifest={p.name:sha(p)for p in [Path(__file__),ROOT/'notes/219_codes_pre.md',DIR/'cdf.csv',
        *[ROOT/'src'/(v+'.py')for v in ('visit_codes','cl_codes_test','cl_visit','cl_visit_eval',
                         'cl_calls_report','cl_speak_report','roster_policy')]]}
    rows=[];trace=[]
    refpath=PANEL/m/'agents.csv'
    if refpath.exists():
        ref={(int(v['seed']),int(v['h']),v['stage'],v['method']):v for v in csv.DictReader(refpath.open())}
        manifest[str(refpath.name)]=sha(refpath)
    else:ref={}
    for s in seeds:
        if speak:
            calls,src,d=hard.audit(m,s)
            manifest[src.name]=sha(src/'complete.json')
        pub=public(s)
        c=histogram(map(fp,pub['roster']))
        assert c==(1,)*18+(2,)
        values=np.array([savings(c,j)for j in range(B+1)])
        for h in (0,1):
            seq=sequences(s,h,pub)
            _,unlinked=common(s,h,pub,seq)
            for k in MEASURE:
                doc=folder(m,s,h,k)
                manifest[doc.name]=sha(doc/'complete.json')
                view=analyze(m,s,h,k,pub,seq)
                policies=dict(**view,**unlinked,generate=direct(doc,s,h,pub,seq))
                w,*_=load_score(m,s,h,k,pub)
                # A fresh control shuffles names only, no knowledge of the assigned profiles.
                rng=roll('219 universal null',s)
                perm=rng.sample(range(B),B)
                users,_,_,masks=seq
                def repair(q):
                    rank=replan(q,users,masks)
                    return linked(pub,seq,rating=rank)[0]
                policies['unpaired']=repair(w[perm])
                if speak:
                    _,answers,_=hard.readout(m,s,h,k,src,d,calls,pub)
                    for t,q in hard.hard_probes(pub,calls,answers).items():
                        if t in ('hard','field','override'):policies[t]=repair(q)
                for method,v in policies.items():
                    err=v['mistakes']
                    count=(err>0).sum(1)
                    assert np.array_equal(v['flawless'],err==0)
                    assert count.shape==(ORDERS*REPEATS,)
                    if (s,h,k,method)in ref:
                        base=ref[s,h,k,method]
                        assert abs(err.mean()-float(base['mistakes']))<1e-8
                        assert abs(v['flawless'].mean()-float(base['flawless']))<1e-8
                    inf=dict(model=m,stage=k,method=method,seed=s,h=h)
                    n=np.bincount(count,minlength=B+1)
                    trace.append(dict(**inf,**{'count_'+str(j):a for j,a in enumerate(n)}))
                    rows.append(dict(**inf,affected=count.mean(),mistakes=err.mean(),gain=values[count].mean(),
                            at_most_two=(count<=2).mean(),perfect=(count==0).mean(),
                            mixture_gain=np.log2(np.exp2(values[count]).mean())))
            print(m,s,h,round(time.monotonic()-t0,2),flush=True)
    fields=['affected','mistakes','gain','at_most_two','perfect','mixture_gain']
    primary=['model','stage','method']
    split=list(grouped(rows,primary+['seed'],fields))
    mean=list(grouped(split,primary,fields,True))
    for v in mean:
        value,a=converse(c,v['affected'])
        v.update(expected_converse=value,coefficient=a)
        assert v['gain']<=v['mixture_gain']+1e-7
    save(out/'histograms.csv',trace)
    save(out/'agents.csv',rows)
    save(out/'split.csv',split)
    save(out/'mean.csv',mean)
    manifest.update({str(p.relative_to(DIR)):sha(p)for p in out.glob('*.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=1))
    print('verified',m,len(rows),'cases',out,round(time.monotonic()-t0,2))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo7','olmo1','olmo7full','olmo1full'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument('--label',default='')
    cli.add_argument('--without-hard',action='store_true')
    a=cli.parse_args()
    assert a.label or (tuple(a.seeds)==SEEDS and not a.without_hard)
    collect(a.model,a.seeds,a.label,not a.without_hard)

