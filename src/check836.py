"""Check coefficients and intervals under a planted interaction and the observed 744 four-display matrix."""
import sqlite3,os,csv
from score835 import analyze,contrasts,trainer,config,paired832,np,sha,load,F
def rows(p):
    with p.open()as f:return list(csv.DictReader(f))
def run(m):
    control=np.zeros((18,2,4,len(F)))
    control[:,0,[0,3]]=1;control[:,1,[1,2]]=1
    assert np.all(contrasts(control)['J']==1)
    assert np.all(contrasts(1-control)['J']==-1)
    rng=np.random.default_rng(836)
    x,y,z=rng.normal(size=(3,18,2,len(F)))
    no=np.stack([x,x+y,x+z,x+y+z],axis=2)
    assert np.max(abs(contrasts(no)['J']))<1e-12
    root=paired832.d.OUT/m/'3';cert=load(root/'checked.json')
    fixture=[]
    for sub,on,off in [('bare','R','D'),('menu','L','F')]:
        name=sub+'_cases'
        p=root/(name+'.csv');assert cert['files'][name]==sha(p)
        for x in rows(p):
            fixture.append(dict(model=m,policy=x['policy'],key=x['key'],api=x['api'],view=on if x['view']=='full'else off,
                sign=int(x['assignment']),start=int(x['at']),pair=int(x['pair']),empty=int(x['empty']),seen=int(x['seen']),
                **{k:int(x[k])for k in F}))
    new=analyze(m,3,fixture)
    h=paired832.OUT/m
    assert load(h/'checked.json')['data']==sha(h/'effects.csv')
    base={(z['metric'],z['rep']):z for z in rows(h/'effects.csv')if z['setup']=='bare-menu'and z['contrast']=='D'}
    count=0
    for z in new['effects']:
        key=z['metric'],z['rep']
        if z['group']=='paired'and z['contrast']=='J'and key in base:
            b=base[key]
            # The exposure-by-menu interaction of study 832 is defined in the opposite direction and at twice the scale.
            for k,u in [('value','value'),('lo','hi'),('hi','lo')]:assert abs(z[k]+float(b[u])/2)<1e-11
            count+=1
    assert count==len(base)==24
    sig=trainer.pins(config(m,'0','X1'))
    assert 'src/serve834.py'in sig['files']
    print('checks',m,'fixture',len(fixture),'contrasts',count,'files',len(sig['files']),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in ('olmo7','olmo1'):run(m)
