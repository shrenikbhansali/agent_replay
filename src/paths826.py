"""Grade neither goals nor labels here. Run each distinct canonical call once per episode."""
import sqlite3,os,sys
import paths785 as prior_impl
import rotate825 as copies
from rotate825 import design,ROOT,Path,hx,sha,put,load,FORMS
from format823 import ref,prev,fit,lib,choose,cur
from paths785 import prior,history,game,joint
from joint674 import view
OUT=ROOT/'results/program/826'
ARMS=tuple(v+form for v in design.ARMS for form in FORMS)
config=view(prior_impl.config,copies=copies)
dest=view(prior_impl.dest,OUT=OUT)
def pin(a):
    p=view(prior_impl.pin,copies=copies)(a)
    for f in [Path(__file__),Path(prior_impl.__file__),Path(joint.__file__)]:
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def action_table(s,k,lines):
    i=int(k)
    users=ref.entries(s,i)
    assert len(users)==84*(i+1)
    slots={};trials={};digests={};index=None;lengths={}
    for form in FORMS:
        messages,routes,bank,ix=design.episodes(s,i,form)
        if index is None:index=ix
        assert index==ix
        for v in design.ARMS:
            out=lines[v][k][form]
            assert set(out)==set(messages)
            for w in ref.VIEWS:
                per=trials[v+form+w]={}
                for x in users:
                    u=x['case'];key=routes[u][w];pred=out[key]
                    assert digests.setdefault(key,pred['digest'])==pred['digest']
                    assert lengths.setdefault((u,w),pred['inputs'])==pred['inputs']
                    f=lib.decode(pred['text'],bank);assert f and lib.emit(f)==pred['text']
                    code=hx([k,u,f]);job=dict(case=u,form=f)
                    assert slots.setdefault(code,job)==job
                    per[u]=code
    assert len(trials)==20
    return slots,trials,index
def checked_models(a):
    lines={};models={};seals={}
    for v in design.ARMS:
        lines[v],checked,seals[v]=copies.access(copies.config(a.m,a.order,v))
        assert len(lines[v])==5
        assert checked['parent']==(None if v=='B'else seals['B'])
        bills=[]
        for i,b in enumerate(checked['bills'][-5:],1):
            stats=b['serve']
            assert stats['F']['index']==stats['L']['index']
            assert b['after']==checked['adapters'][str(i)]
            if v=='B':
                assert b['start']==checked['adapters'][str(i-1)]
            else:
                control=models['B']['bills'][i-1]
                assert b['start']==control['start']
                for key in ('order','inputs','outputs','padded','features','support','near','size','steps'):
                    assert b['train'][key]==control['train'][key]
            # The original simulation indexes post-initial transitions starting at 0.
            bills.append(dict(b,serve=dict(stats,index=stats['F']['index'])))
        models[v]=dict(checked,bills=bills)
    return lines,models,seals
collect=view(prior_impl.collect,action_table=action_table,checked_models=checked_models)
tests=view(prior_impl.tests,collect=collect)
checked=view(prior_impl.checked,collect=collect,dest=dest,pin=pin)
main=view(prior_impl.main,config=config,pin=pin,tests=tests,dest=dest)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
