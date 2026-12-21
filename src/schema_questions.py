"""Natural Spider workloads. All forecast files predate reading the evaluation footprints here."""
from schema_pair import softmax,polar,pos,tie,location,lexgrid,scores,read,OUT,dumpcsv,summary
import numpy as np,sys
from schema_pair import actual
from collections import defaultdict
def question_sets():
    questions=read('requests')
    answers=read('answers')
    gold=defaultdict(list)
    for i,d,text in questions:
        row=answers[str(i)]
        gold[d].append(row['relations'])
    return gold
def assess(db,z,w,y,refs):
    n=z.shape[1]
    if n<3:return
    choose=y.sum(1)==1
    perm=tie(db,n)
    g=z[choose][:,perm]
    true=y[choose][:,perm]
    if not len(g):return
    i=np.argmax(true,1)
    q=w[:,perm]
    keep=[j for j,t in enumerate(refs)if t]
    if not keep:return
    demand=np.zeros_like(q,bool)
    for j,t in enumerate(refs):demand[j,t]=True
    demand=demand[:,perm][keep]
    # Pair indices depend only on eligibility, not on the scoring agent.
    l,r=np.indices((len(g),len(keep)))
    l,r=l.ravel(),r.ravel()
    a=i[l]
    need=demand[r]
    this=softmax(g)[l]
    nxt=softmax(q[keep])[r]
    order,area=polar(this,nxt)
    ranks=pos(order)
    rank=location(ranks,a)
    def qscore(d):
        # When start is uniform the length up to the one current success is uniform.
        # Table j is included iff that length is greater than its backward distance.
        distance=(d*(rank[:,None]-ranks))%n
        allok=1.-np.where(need,distance,0).max(1)/n
        pct=1.-np.sum(distance*need,1)/(need.sum(1)*n)
        return allok,pct
    plus,fp=qscore(1)
    minus,fm=qscore(-1)
    flat=area<=1e-12
    def mix(a,b):
        return np.where(flat,.5*(a+b),a),np.where(flat,.5*(a+b),b)
    plus,minus=mix(plus,minus)
    fp,fm=mix(fp,fm)
    greedir=pos(np.argsort(-this,kind='stable'))
    ag=location(greedir,a)
    bg=np.where(need,greedir,0).max(1)
    targetdir=pos(np.argsort(-nxt,kind='stable'))
    ah=location(targetdir,a)
    bh=np.where(need,targetdir,0).max(1)
    m=need.sum(1)
    inside=location(need,a)
    unif=1./(1.+m-inside)
    unif_frac=.5+.5*inside/m
    for group,k in [('all',m>=1),('one',m==1),('many',m>=2),('outside',~inside),('one_out',(~inside)&(m==1))]:
        if not k.any():continue
        def o(z):return float(np.mean(z[k]))
        yield dict(db=db,n=n,group=group,pairs=int(k.sum()),questions=len(set(r[k])),current_cost=.5*(n+1),
            greedy_cost=o(ag+1),pending_cost=o(ah+1),uniform=o(unif),mix=o(.5*(plus+minus)),
            plus=o(plus),minus=o(minus),greedy=o(bg<=ag),pending=o(bh<=ah),gain=o(plus-unif),
            gap=o(plus-minus),unif_frac=o(unif_frac),plus_frac=o(fp),minus_frac=o(fm),gain_frac=o(fp-unif_frac),
            question_top=o(location(need,np.argmax(nxt,1))),goal_top=o(location(true[l],np.argmax(this,1))))
def run(methods):
    gold=question_sets()
    field,question,cat=map(read,('fields','questions','catalog'))
    out=[]
    for m in methods:
        lex=m=='lex'
        if not lex:zs=scores(m);ws=scores(m,'questions')
        for db,d in field.items():
            if len(d['actions'])<3:continue
            z=lexgrid(d['tasks'],d['actions'])if lex else zs[db]
            w=lexgrid(question[db]['tasks'],d['actions'])if lex else ws[db]
            y=actual(d,cat[db])
            assert y.shape==z.shape and w.shape==(len(gold[db]),y.shape[1])
            out.extend(dict(arm=m,**r)for r in assess(db,z,w,y,gold[db]))
    stats=list(summary(out,seed=241))
    for t in stats:
        if t['group']=='all'and t['metric']in ('uniform','plus','minus','greedy','gain','gap','gain_frac'):
            print(t['arm'],t['metric'],t['units'],t['pairs'],*(round(t[k],4)for k in ('mean','lo','hi')))
    dumpcsv(OUT/'workload241_schemas.csv',out)
    dumpcsv(OUT/'workload241_stats.csv',stats)
if __name__=='__main__':run(['lex','olmo1','olmo7','olmo13'])
