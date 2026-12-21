"""Illustrative request. Choose the lowest MASSIVE id in seed 11 that meets the stated selection."""
from cl_alias_eval import *
from cl_alias_report import read
from cl_delta_report import save,DEST
import csv
def selection():
    rows=list(csv.DictReader(open(DEST/'alias_olmo1/details_B.csv')))
    init={int(r['j'])for r in rows if r['seed']=='11'and r['stage']=='warm'and float(r['avg_direct_F'])==1}
    ex=[int(r['j'])for r in rows if r['seed']=='11'and r['stage']=='other'and float(r['avg_stale'])==float(r['avg_inv3_F'])==1 and int(r['j'])in init]
    return min(ex),len(ex)
def retrieve():
    ex,n=selection();s=11
    i,t=next((i,x)for i,x in enumerate(group(s,'B'))if x['j']==ex)
    assert ex==85 and t['en']=="tell me today's date"
    print(ex,n,t['en'],t['order'],t['key'],ACTIONS[t['now']],flush=True)
    rows=[];codes=[];act=[]
    for h in HIST:
        current=read('olmo1',s,h,'other')[0]['B_active'][i]
        prior=read('olmo1',s,h,'warm')[0]['B_active'][i]
        observed=current[INDEX3].astype(np.float64)
        fitted=estimate('code3',observed[None])[0]
        which=t['order'].index(source(t,h))
        assert which==fitted.argmax() and np.all(observed.argmax(1)==t['now'])
        assert np.all(prior.argmax(1)==TABLE[:,which])and np.all(current.argmax(1)==t['now'])
        rows.append(dict(h=h,id=ex,name=source(t,h),now=ACTIONS[t['now']],**dict(zip(t['order'],fitted))))
        for k,j in enumerate(INDEX3):
            codes.append(dict(h=h,id=ex,query=k,row=int(j),order=t['order'],board=''.join(ACTIONS[c]for c in TABLE[j]),
                    **dict(zip(ACTIONS,observed[k]))))
        for k in range(V):
            act.append(dict(h=h,row=k,expected=TABLE[k,which],before=prior[k].argmax(),after=current[k].argmax()))
        print(h,observed.round(2).tolist(),fitted.round(3),flush=True)
    for f,z in [('scores',rows),('probes',codes),('choices',act)]:save(DEST/'illustration'/(f+'.csv'),z)
if __name__=='__main__':retrieve()
