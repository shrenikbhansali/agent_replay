"""Aggregate per-request behavior, preserving paired outcomes and complementary practice assignments."""
import sys,os,sqlite3
from pathlib import Path
import numpy as np
import sqlswap1200 as w
import sqlbird1201 as u
import report1194 as spider
from sqlswap1200 import b,a,ROOT,MODELS,VIEWS,hx,sha,load,freeze,l
from bxproof import tasks,confirm
from intervals1168 import Paired
SIDES=('L','R')
COLS=('success','tolerant','valid','tokens','truncated','copy','corrected','spoiled',
      'overruled_right','wrong_copy_over_right','fixed_solo','lost_solo')
def base(corpus):
    if corpus=='spider':
        goals,unfiltered,raw,empty=spider.bases()
        advice=b.resources()[3]
        return goals,advice,{m:x[:,0]for m,x in unfiltered.items()},empty,raw
    assert corpus=='bird'
    goals=u.z.inputs()['goals']
    check=load(u.OUT/'verified.json')
    assert check['receipt']==sha(u.p.MANIFEST)
    advice,rec=u.p.sources(check['tags'])
    assert advice==load(u.p.ADVICE)and rec==check['stats']
    first=load(u.OUT/rec['o37']['job']/'grades.json')['draft']
    return goals,advice,{m:np.asarray(r['outcomes'])[:,0]for m,r in rec.items()},[r['empty']for r in first],rec
def score(decoded,grades,texts,correct,tk,goals,advice):
    blind=[x['success']for x in grades['none']]
    y=[]
    for v in VIEWS:
        rows=[]
        for i,g in enumerate(goals):
            grade=grades[v][i];win=grade['success'];hyp=decoded[v][i];ids=texts[v][i]
            entries=[win,grade['tolerant'],grade['valid'],len(ids),ids[-1]!=tk.eos_token_id]
            if v=='none':entries.extend([0]*7)
            else:
                draft=advice[v][g['id']]
                copy=int(hyp==draft and draft!='[no complete query]')
                good=bool(correct[v][i])
                if copy:assert good==win
                entries.extend([copy,int(win and not good),int(good and not win),int(blind[i]and not good),
                      int(blind[i]and not good and copy),int(win and not blind[i]),int(blind[i]and not win)])
            assert len(entries)==len(COLS)
            rows.append(list(map(int,entries)))
        y.append(rows)
    return np.stack(y,axis=1)
def collect(corpus,tags):
    goals,advice,correct,empty,proposals=base(corpus)
    names=sorted(set(z['db']for z in goals));groups=[names.index(x['db'])for x in goals]
    module=w if corpus=='spider'else u
    audit=load(w.OUT/'audit.json')
    assert audit['sources']==w.pins('o37')
    devices={};fixed={};seq={};cache={};runs={};grid={};partners={}
    for t in tasks(tags,'sqlswap1200'if corpus=='spider'else'sqlbird1201'):
        job=t['job'];node=module.OUT/job
        info,trace=confirm(module.OUT,t)
        m,seed,side,n,mode=w.args_for(t['args'])
        assert trace['seed']==seed and m==trace['model']and info['args']==t['args']
        assert module.pins(m)==info['pins']and info['device']==devices.setdefault(m,info['device'])
        state=info['state'];ds=info['training']
        assert state['before']==fixed.setdefault((m,seed),state['before'])and state['after']!=state['before']
        token_budget=info['budget'];assert token_budget==fixed.setdefault((m,'budget'),token_budget)
        reference=audit['pairs'][str(seed)]
        for label,z in [(side,ds),('R'if side=='L'else'L',ds['complement'])]:
            for k,v in reference['/'.join([label,mode,str(n)])].items():assert z[k]==v
        assert ds['stats']['steps']==96 and ds['stats']['n']==768 and ds['altered']==n
        if m not in cache:
            tk=l.c.get_tokenizer(m);cache[m]=(tk,len(tk))
        tk,size=cache[m];grades,details=a.get_scores(node,goals,info,trace['check'])
        texts={};decoded={}
        for v in VIEWS:
            metrics=info['metrics'][v]
            assert metrics['inputs']==seq.setdefault((v,m),metrics['inputs'])
            assert [int(x['empty'])for x in grades[v]]==list(map(int,empty))
            ys=a.read(node/(v+'.jsonl.gz'));assert len(ys)==len(goals)
            texts[v]=ys;decoded[v]=[a.parse(tk,y,size)for y in ys]
            assert hx(decoded[v])==metrics['output']
        numbers=score(decoded,grades,texts,correct,tk,goals,advice)
        assert numbers.shape==(len(goals),3,len(COLS))
        runs[job]=dict(trace,state=state,grades=sha(node/'scores.json'),budget=token_budget,outcomes=numbers.tolist())
        key=(m,n,mode)
        place=grid.setdefault(key,{}).setdefault(seed,{})
        assert side not in place
        place[side]=numbers
        partners.setdefault((m,n,mode,seed),{})[side]=job
    assert runs
    for (m,n,mode,seed),by_side in partners.items():
        assert set(by_side)==set(SIDES),by_side
        p,q=[runs[by_side[v]]['inputs']for v in SIDES]
        for k in p['complement']:assert p['complement'][k]==q[k]and q['complement'][k]==p[k]
        assert p['order']==q['order']and p['visibility']==q['visibility']
        for metric,level in [('inp',(m,'paired_inputs',mode,seed)),
                             ('out',(m,'paired_output',seed))]:
            count=p['stats'][metric]+q['stats'][metric]
            assert fixed.setdefault(level,count)==count
    return dict(groups=groups,empty=list(map(int,empty)),correct={k:v.tolist()for k,v in correct.items()},
                proposals=proposals,runs=runs),grid
def analyze(data,grid,seed=1200):
    groups=data['groups'];n=len(groups);empty=np.asarray(data['empty'],dtype=bool)
    draft={m:np.asarray(v,dtype=bool)for m,v in data['correct'].items()}
    masks={'all':np.ones(n,dtype=bool),'nonempty':~empty,'disagree':draft['o37']!=draft['qwen3']}
    for m in MODELS:
        masks[m+'_right']=draft[m];masks[m+'_wrong']=~draft[m]
    samplers={}
    def sampler(k,ns):
        if (k,ns)not in samplers:
            selected=[g for g,y in zip(groups,masks[k],strict=True)if y]
            samplers[k,ns]=Paired(selected,ns,seed)if len(set(selected))>1 else None
        return samplers[k,ns]
    def summary(y):
        ns=len(y);result={}
        for j,v in enumerate(VIEWS):
            m={}
            for k,col in enumerate(COLS):
                if v=='none'and k>=5:continue
                m[col]=sampler('all',ns).effect(y[:,:,j,k],1 if col=='tokens'else 100)
            for mask in (['nonempty','disagree']+([]if v=='none'else[v+'_right',v+'_wrong'])):
                if np.array_equal(masks['all'],masks[mask]):continue
                ci=sampler(mask,ns)
                if ci is None:continue
                idx=[0]if v=='none'else [0,5]
                for k in idx:m[COLS[k]+'_'+mask]=ci.effect(y[:,:,j,k][:,masks[mask]])
            if v!='none':
                blind=y[:,:,0,0];assisted=y[:,:,j,0]
                m['gain_vs_solo']=sampler('all',ns).effect(assisted-blind)
            result[v]=m
        return result
    pooled={};results={};contrasts={}
    for key,cells in sorted(grid.items()):
        m,dose,mode=key;tag='/'.join([m,mode,str(dose)]);seeds=sorted(cells)
        both=np.array([[cells[s][z]for z in SIDES]for s in seeds])
        assert both.shape==(len(seeds),2,n,3,len(COLS))
        y=both.mean(axis=1)
        pooled[key]=dict(zip(seeds,y,strict=True))
        est=summary(y)
        for j,v in enumerate(MODELS,1):
            est[v]['gain_vs_draft']=sampler('all',len(seeds)).effect(y[:,:,j,0]-draft[v][None,:])
        counts=both.sum(axis=2)
        results[tag]=dict(seeds=seeds,totals=counts.tolist(),estimates=est)
        print(tag,seeds,'correct',counts[:,:,:,0].mean((0,1)).round(2),'copied',counts[:,:,:,5].mean((0,1)).round(2),flush=True)
    def compare(k1,k0,label):
        left=pooled.get(k1,{});right=pooled.get(k0,{})
        paired=sorted(set(left)&set(right))
        if not paired:return
        delta=np.stack([left[s]-right[s]for s in paired])
        estimates=summary(delta)
        reading=delta[:,:,1,0]-delta[:,:,2,0]
        interaction=sampler('all',len(paired)).effect(reading)
        assert label not in contrasts
        contrasts[label]=dict(seeds=paired,left=k1,right=k0,estimates=estimates,change_olmo_minus_qwen=interaction)
        print(label,paired,[round(estimates[v]['success']['mean'],2)for v in VIEWS],flush=True)
    for m,n0,v in sorted(pooled):
        key=m,n0,v
        if n0:compare(key,(m,0,v),f'{m}/{v}/{n0}-0')
        if v=='cue':
            for other in ('none','mix'):compare(key,(m,n0,other),f'{m}/{n0}/cue-{other}')
    return dict(counts={k:int(v.sum())for k,v in masks.items()},outcomes=results,contrasts=contrasts)
def catalog():
    return {str(p.relative_to(ROOT)):sha(p)for p in (Path(__file__),Path(u.__file__),Path(w.__file__),
        Path(spider.__file__),Path(u.z.__file__),Path(u.p.__file__),w.PLAN,u.z.PRE,w.OUT/'audit.json',
        ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
def analyze_both(name,tags):
    results={};fits={};correspondence={}
    for corpus,worker in [('spider','sqlswap1200'),('bird','sqlbird1201')]:
        if not list(tasks(tags,worker)):continue
        data,grid=collect(corpus,tags)
        results[corpus]=dict(data,**analyze(data,grid,1200 if corpus=='spider'else 1201))
        for j,r in data['runs'].items():
            key='/'.join(r['args']);fits.setdefault(key,{})[corpus]=(j,r)
    for key,by in fits.items():
        if len(by)!=2:continue
        x,a0=by['spider'];y,a1=by['bird']
        assert a0['inputs']==a1['inputs']and a0['device']==a1['device']and a0['budget']==a1['budget']
        assert a0['state']['before']==a1['state']['before']
        correspondence[key]=dict(spider=x,bird=y,identical=a0['state']['after']==a1['state']['after'])
    assert results
    print('Identical across corpora',sum(q['identical']for q in correspondence.values()),'of',len(correspondence),flush=True)
    freeze(w.OUT/(name+'.json'),dict(job=os.environ['SLURM_JOB_ID'],sources=catalog(),columns=COLS,
            sides=SIDES,views=VIEWS,corpora=results,correspondence=correspondence))
def test():
    data=dict(groups=[i//2 for i in range(12)],empty=[0]*12,correct={'o37':[1,0]*6,'qwen3':[0,1]*6})
    base=np.zeros((12,3,len(COLS)));shift=base.copy();shift[::2,1,5]=1
    shift[::3,0,0]=1;shift[1::2,2,0]=1
    grid={('x',0,'cue'):{1:{'L':base,'R':base}},('x',298,'cue'):{1:{'L':shift,'R':base}}}
    d=analyze(data,grid)['contrasts']['x/cue/298-0']
    assert np.isclose(d['estimates']['o37']['copy_o37_right']['mean'],50)
    assert np.isclose(d['estimates']['o37']['copy_o37_wrong']['mean'],0)
    assert np.isclose(d['change_olmo_minus_qwen']['mean'],-25)
    assert np.isclose(d['estimates']['none']['success']['mean'],100/6)
    print('Complement and conditional contrast tests passed.')
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:analyze_both(sys.argv[1],sys.argv[2:])
