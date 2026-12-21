"""Translate replies with the earlier fixed compiler. Bring forward locked controls without any grades."""
from board484 import load,locked,output,DOC,ROOT,read,write,sha,os,sys,Path
from check484 import verified,CHECK
from alias484 import deploy
from seal482 import output as existing,locked as prior
from collections import Counter
POL='NHOAGR'
def inputs(m,stage):
    return {str(p.relative_to(ROOT)):sha(p)for p in [DOC,CHECK,Path(__file__),ROOT/'src/alias484.py',ROOT/'src/seal482.py',
            output(m,stage)/'seal.json',existing(m,stage)/'seal.json']}
def assemble(m,stage):
    checked=verified();z=load()
    s,current=locked(m,stage)
    a,raw=prior(m,stage)
    assert s['actors']==a['actors']
    codes=Counter();agents={}
    for k in s['actors']:
        actions={};agents[k]=actions
        for u,row in z['items'].items():
            replies={v:current[k][key]for v,key in row['requests'].items()}
            maps=z['mappings'][row['db']]['maps']
            acts={p:raw[k][u][p]for p in 'NHO'}
            for p in 'AGR':
                paths=[replies['A']]*2 if p=='A'else [replies[p+str(i)]for i in range(2)]
                sql=[]
                for c,node in zip(paths,maps):
                    t,how=deploy(c['sql'],node)if p in 'AR'else(c['sql'],'unmodified')
                    sql.append(t)
                    codes[k,p,how]+=1
                acts[p]=dict(sql=sql,inp=[q['inp']for q in paths],out=[q['out']for q in paths])
            assert sorted(acts)==sorted(POL)
            actions[u]=acts
        assert set(actions)==set(raw[k])
    d=output(m,stage)
    log=[dict(actor=k,method=p,status=t,n=n)for (k,p,t),n in sorted(codes.items())]
    print('locked',write(d/'translated.json',dict(files=inputs(m,stage),actors=s['actors'],log=log,
         queries=write(d/'programs.json',agents))))
def retrieve(m,stage):
    d=output(m,stage);s=read(d/'translated.json')
    assert s['files']==inputs(m,stage)and s['queries']==sha(d/'programs.json')
    return s,read(d/'programs.json')
if __name__=='__main__':
    os.umask(0o077);assemble(*sys.argv[1:])
