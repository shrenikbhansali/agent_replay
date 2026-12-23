"""One supervised token intervention with fixed states, same agent and authentic alternatives."""
import sqlite3,os,sys
from pathlib import Path
import forks1199 as f
from forks1199 import g,ROOT,OUT,INDEX,load,hx,sha
import same1198 as w
from same1198 import l
SWAP=('swap','half','quarter','first','later')
MASK=('hide','random','matched')
baseline_pins=w.pins
baseline_args=w.verify_args
def pins(env,m,donor):
    return {**baseline_pins(env,m,donor),**f.sources(),str(INDEX.relative_to(ROOT)):sha(INDEX),
            str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
def verify_args(args):
    assert len(args)==9 and args[-1]in (*SWAP,*MASK)
    return baseline_args(args[:-1])
def label_hash(pairs):
    return hx(sorted(hx([k,y])for k,y in pairs))
def fit_data(tk,args):
    env,m,seed,donor,arm,v,group,mode=verify_args(args)
    op=args[-1];swap=op in SWAP
    assert group=='common'and mode in f.VIEWS and (swap or mode=='cue')
    assert load(INDEX)['sources']==f.sources()
    chosen,points,stat=f.choose(env,donor,arm,v,seed,op)
    other='none'if v=='cue'else'cue'
    xs,old=g.training(tk,env,seed,donor,arm,group,v,mode)
    alt,secondary=g.training(tk,env,seed,donor,arm,group,other if swap else v,mode if swap else'none')
    assert old['order']==secondary['order']and old['keys']==secondary['keys']
    edits=[];out=[];prompts=[];oldprompts=[];newy=[];oldy=[];oldlabels=[];newlabels=[]
    for batch,second in zip(xs,alt,strict=True):
        row=[]
        for (k,x,y,p),(q,x2,y2,p2)in zip(batch,second,strict=True):
            assert k==q and p==p2==1
            xx=x;yy=y
            if k in chosen:
                if swap:
                    assert x==x2 and y!=y2
                    assert points[v][k]['state']==points[other][k]['state']
                    for vids,view in [(y,v),(y2,other)]:
                        assert vids[-1]==tk.eos_token_id
                        text=l.c.decoded(tk,x+vids[:-1])
                        assert text.endswith(points[view][k]['target'])
                    yy=y2
                else:
                    assert x!=x2 and y==y2
                    xx=x2
                edits.append(k)
                oldy.append((k,y));newy.append((k,yy))
            assert (x!=xx)==(k in chosen and not swap)and (y!=yy)==(k in chosen and swap)
            oldprompts.append((k,x));prompts.append((k,xx))
            oldlabels.append((k,y));newlabels.append((k,yy))
            row.append((k,xx,yy,p))
        out.append(row)
    assert set(edits)==chosen and len(edits)==len(chosen)
    assert (prompts==oldprompts)==swap and (newlabels!=oldlabels)==swap
    new=l.summarize(out)
    assert all(new[k]==old['stats'][k]for k in ('n','steps','mass','nonzero'))
    if swap:assert new['inp']==old['stats']['inp']
    else:assert new['out']==old['stats']['out']
    oldagree=sum(points[v][i]['agreement']for i in chosen)
    newagree=sum(points[other if swap else v][i]['agreement']for i in chosen)
    return out,dict(stats=new,keys=old['keys'],games=old['games'],order=old['order'],inputs=hx(out),old=old,
        new_labels=hx(newlabels),old_labels=hx(oldlabels),old_prompts=hx(oldprompts),prompts=hx(prompts),
        change=op,old_selected=label_hash(oldy),new_selected=label_hash(newy),
        removed=0 if swap else len(chosen),agreement_delta=newagree-oldagree,**stat)
def preflight(env,m,donor='o37',arm='A'):
    w.configure(env,m);tk=l.c.get_tokenizer(m)
    seed={'alf':116801,'shop':119101}[env]
    for op in ('swap','hide','matched'):
        markers=[]
        for v in f.VIEWS:
            x,ds=fit_data(tk,[env,m,seed,donor,arm,v,'common','cue',op]);markers.append(ds)
            print(env,m,v,op,ds['count'],ds['agreement_delta'],ds['stats'],ds['residual'],flush=True)
        if op=='swap':
            for i in (0,1):assert markers[i]['old_selected']==markers[1-i]['new_selected']
            assert sum(r['stats']['out']-r['old']['stats']['out']for r in markers)==0
def run(args,job,check):
    assert w.pins==baseline_pins and w.verify_args==baseline_args
    w.OUT=OUT;w.pins=pins;w.verify_args=verify_args;w.fit_data=fit_data
    w.run(args,job,check)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='preflight':preflight(*sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
