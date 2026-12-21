"""Reproduce the block's public retrieval ranking on available BLAS kernels without using any grades."""
import sys,os,subprocess
def check(s,arm,k):
    from streams import args,public,block,read,ROOT,init,memory,keys,text
    import numpy as np
    a=args(s,arm,k);v=public();env=init(v)
    f,=(ROOT/'runs').glob('continual384_'+s+'_'+arm+'_'+k+'_*')
    bank=[]
    print('kernel',os.getenv('OPENBLAS_CORETYPE','auto'),np.__version__,flush=True)
    for t in (1,2,3):
        if not (f/str(t)/'retrieved.json').is_file():continue
        U=(block(v,a,t+1)if t<3 else [])+v['dev']
        bank.extend(read(f/str(t)/'history.json')['M'])
        orig=read(f/str(t)/'retrieved.json')
        _,cur=memory(env,bank,U)
        mis=[u for u in U if orig[u]!=cur[u]]
        print('mismatch',t,len(mis),len(U))
        ids=[x[0]for x in bank]
        g=keys(*[[text(env.work[u]['q'])for u in q]for q in (ids,U)])
        def z(u,L):return [float(g[U.index(u),ids.index(x)])for x in L]
        if mis:
            print('examples',[(u,orig[u],cur[u],z(u,orig[u]),z(u,cur[u]))for u in mis[:2]])
            print('max score diff',max(np.max(np.abs(np.subtract(z(u,orig[u]),z(u,cur[u]))))for u in mis))
if __name__=='__main__':
    if len(sys.argv)==4:
        print(next(q for q in open('/proc/cpuinfo')if q.startswith('model name')))
        for core in ['SapphireRapids','Cooperlake','Prescott','Nehalem','Barcelona','SkylakeX','Sandybridge','Haswell']:
            if core=='SkylakeX'and 'avx512f'not in open('/proc/cpuinfo').read():continue
            env=dict(os.environ,OPENBLAS_VERBOSE='2')
            if core!='auto':env['OPENBLAS_CORETYPE']=core
            z=subprocess.run([sys.executable,*sys.argv,'single'],env=env)
            print('returned',core,z.returncode)
    else:check(*sys.argv[1:4])
