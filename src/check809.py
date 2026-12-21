"""Known-answer check on a dummy policy before the joint retrieval assessment."""
import sqlite3,os,sys,csv
import compare809 as s
from compare809 import np
def check():
    with (s.hits801.OUT/'cases.csv').open()as f:
        rows=[dict(api=x['api'],source=int(x['source']),incoming=int(x['installed']),release=int(x['checkpoint'])+1,
                key=x['key'],seen=int(x['repeat']),empty=int(x['empty']),W_tool2=int(x['W_tool2']),E_tool2=int(x['E_tool2']))
                for x in csv.DictReader(f)if int(x['checkpoint'])!=4]
    assert len(rows)==1792
    arr=np.zeros((len(rows),2,len(s.CONDS),len(s.FIELDS)))
    # Always miss except after practice with matched E5 retrieval under RE.
    for h in ('valid','eos','wrong'):arr[:,:,:,s.FIELDS.index(h)]=1
    j=s.CONDS.index('RE.RE')
    for v in ('joint','method','arguments'):arr[:,1,j,s.FIELDS.index(v)]=1
    arr[:,1,j,s.FIELDS.index('wrong')]=0
    # Raw tool coverage from 801 is independently weighted and already measured.
    for k,r in enumerate(rows):
        arr[k,:,:,s.FIELDS.index('near')]=r['E_tool2']
    stats=s.analysis('dummy',rows,arr)
    with (s.hits801.OUT/'means.csv').open()as f:
        controls={x['group']:float(x['tool2'])for x in csv.DictReader(f)if x['rule']=='E'}
    n=0
    for x in stats['means']:
        y=x['group'];u=y.split('_')[0]
        if y!=u and not y.endswith('_novel'):continue
        base={'all':'mixed','incoming':'new','earlier':'earlier'}[u]+y[len(u):]
        assert abs(x['near']-controls[base])<1e-10
        n+=1
    m=0
    for z in stats['effects']:
        if z['metric']=='joint'and z['contrast']in ('expert.gain.RE','buffer','mixed.gain.RE'):
            expected=int(z['when']!='before'and z['contrast']!='mixed.gain.RE')
            for h in ('point','lo','hi'):
                if z[h]!='':assert abs(z[h]-expected)<1e-10,(h,z)
            m+=1
    assert n==420 and m>=27
    print('verified aggregate cells',n,'synthetic',m,'draws',s.DRAWS,flush=True)
if __name__=='__main__':check()
