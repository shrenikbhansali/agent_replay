"""Compare the same induced glossary as a description, executable interface or both."""
from link484 import retrieve,POL,output,existing,sha,read,write,ROOT,Path,os,sys
from grade482 import measure,tables,selftest,checks,load,csvfile,np
def run(m,stage):
    dst=output(m,stage);lock,programs=retrieve(m,stage)
    assert not (dst/'graded.json').exists()
    selftest();actors=lock['actors'];data,diag,status,spent=measure(actors,programs,load(),POL)
    old=existing(m,stage);grade=read(old/'graded.json')
    assert grade['seal']==sha(old/'seal.json')and all(sha(old/p)==t for p,t in grade['files'].items())
    x=np.load(old/'raw.npz',allow_pickle=False)
    nmatch=0
    for key,arr in data.items():
        if key[1]in 'NHO':
            assert np.array_equal(arr,x['_'.join(key)])
            nmatch+=1
    assert nmatch==len(actors)*3*13,nmatch
    masks=tables(dst,data,diag,actors,POL,comparisons=['AH','AN','AG','RG','RA','GH','GN','AO','HO','HN'])
    assert masks==grade['panels'] and sha(dst/'subgroups.csv')==sha(old/'subgroups.csv')
    np.savez_compressed(dst/'raw.npz',**{'_'.join(k):v for k,v in data.items()})
    csvfile(dst/'translations.csv',lock['log'])
    csvfile(dst/'status.csv',[dict(actor=k,policy=v,result=tag,n=c)for (k,v,tag),c in sorted(status.items())])
    print('graded',write(dst/'graded.json',dict(files={p.name:sha(p)for p in [dst/'raw.npz',*sorted(dst.glob('*.csv'))]},
       code={p.name:sha(p)for p in (Path(__file__),ROOT/'src/grade482.py')},seal=sha(dst/'translated.json'),
       oracle=checks('7',4),panels=masks,installed_executions=spent,matched=nmatch)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
