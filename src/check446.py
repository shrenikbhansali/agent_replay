"""Quantify how much of the training interaction arises when local validity is guaranteed."""
from overlap445 import *
from pool420 import SEEDS
OUT2=ROOT/'results/skills/validity446'
def analyze(s,tool):
    root=OUT2/(('tool'if tool else'sql')+s)
    root.mkdir(parents=True,exist_ok=True);assert not (root/'complete.json').exists()
    x,ref,y,O,h=get(s,tool);n=len(ref)
    v={}
    for j,k in enumerate(SEEDS if tool else seeds(s)):
        if tool:
            p=seed442.checked(s,k)['body']
        else:
            a,p,_=previous(s,k)
        if not tool:assert [u for u,t in ref]==p['dev']
        for b in 'DM':
            for c in set(''.join(ARCH)):
                label=b+'.'+c
                tag=b+str(j),c
                if tool:ok=[p[label][u][0]is not None for u,t in ref]
                else:
                    z=a.keys.index(label)
                    ok=[p['obs'][u]['meta'][z][0]=='ok'for u,t in ref]
                v[tag]=np.asarray(ok,int)
                assert np.all(y[tag]<=v[tag])
    out={};rows=np.arange(n)
    for g in ARCH:
        scores=[]
        for i,j in itertools.permutations('012',2):
            a={};Y={};C={};V={};F={};B={}
            for l,r in itertools.product('DM',repeat=2):
                z=x[g][key(l+i,r+j)]['choices']['set'][-n:]
                k=l+r
                tags=[(l+i,g[0]),(r+j,g[1]),(r+j,g[2])]
                arr=np.stack([y[t]for t in tags],1)
                val=np.stack([v[t]for t in tags],1)
                Y[k]=arr.max(1);V[k]=val.max(1);C[k]=arr[rows,z];F[k]=val.min(1)
                B[k]=val[:,0]*val[:,1:].max(1)
                assert np.all(val[rows,z]<=V[k])
            calc=lambda A:.5*(A['DM']+A['MD']-A['DD']-A['MM'])
            a['valid']=calc(V);a['reach']=calc(Y);a['chosen']=calc(C)
            a['wrong']=a['valid']-a['reach'];a['miss']=a['reach']-a['chosen']
            for tag,Z in [('possible',V),('nomissing',F),('blocks',B)]:
                mask=np.logical_and.reduce(list(Z.values()))
                a[tag]=mask.astype(float)
                for p in ('reach','chosen','valid'):
                    a[tag+'_'+p]=a[p]*mask
                    a['other_'+tag+'_'+p]=a[p]*(~mask)
                    if p=='valid':assert np.allclose(a[tag+'_'+p],0)
            assert np.all(a['nomissing']<=a['blocks'])and np.all(a['blocks']<=a['possible'])
            scores.append(a)
        for p in scores[0]:
            out[g+'_'+p]=np.mean([q[p]for q in scores],axis=0)
            label={'reach':'union','chosen':'chosen','valid':'anyvalid','wrong':'validwrong'}.get(p,'')
            if label and g+'_context_apart_'+label in O:assert np.isclose(out[g+'_'+p].mean(),O[g+'_context_apart_'+label])
        print('block',root.name,g,*[round(100*out[g+'_'+p].mean(),3)for p in (
            'valid','wrong','reach','chosen','possible','possible_reach','possible_chosen',
            'blocks','blocks_reach','blocks_chosen','nomissing','nomissing_reach','nomissing_chosen')])
    for k in ('valid','wrong','reach','chosen','possible_reach','possible_chosen',
             'blocks_reach','blocks_chosen','nomissing_reach','nomissing_chosen'):
        out['MCE-DMX_'+k]=out['MCE_'+k]-out['DMX_'+k]
    if tool:csvfile(root/'all.csv',bands(ref,out))
    else:dump(root,'all',np.array([t for u,t in ref]),np.ones(n,bool),out)
    print('done',root.name,write(root/'complete.json',dict(files=h,source={p:sha(ROOT/'src'/p)for p in ('check446.py','overlap445.py')},table=sha(root/'all.csv'))))
if __name__=='__main__':
    for s,t in [('7',False),('1',False),('13',False),('1',True),('7',True)]:analyze(s,t)
