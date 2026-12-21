"""Check numerical sensitivity of the saved controller to available BLAS reductions."""
import os,sys,subprocess
if len(sys.argv)==1:
    for arch in ['default','SandyBridge','Haswell','Nehalem','SkylakeX','Cooperlake','Zen','Prescott','Core2']:
        env=dict(os.environ)
        if arch!='default':env['OPENBLAS_CORETYPE']=arch
        subprocess.run([sys.executable,__file__,arch],env=env,check=True)
else:
    from lesson_stream import *
    from lesson_report import runpath
    sys.path.append(str(ROOT/'.flowdeps'))
    for model in ('olmo1','olmo7'):
        stream=source235(231)
        f=runpath(model,231)/'charge'/'round1'
        ref=load(f/'episodes.json')[:64]
        p=np.load(f/'belief.npy')
        ep,again=collect(stream[:64],p,memory([]),231,'charge',0)
        print(sys.argv[1],model,{k:sum(x[k]!=v[k]for x,v in zip(again,ref))for k in ref[0]})

