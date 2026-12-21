from cl_world_train import *
from transformers import AutoTokenizer
import inspect
def audit(module):
    todo=[v for v in vars(module).values()if inspect.isfunction(v)and v.__module__==module.__name__]
    for func in todo:
        assert all(x in vars(module)for x in inspect.getclosurevars(func).globals)
        for n in inspect.getclosurevars(func).unbound:
            import dis
            import builtins
            if n in vars(module) or n in vars(builtins):continue
            missing=[x for x in dis.Bytecode(func) if x.opname=='LOAD_GLOBAL'and x.argval==n]
            assert not missing,(module.__name__,func.__name__,n)
if __name__=='__main__':
    import cl_world_train,cl_open,cl_continue,cl_factor_train
    for m in (cl_world_train,cl_open,cl_continue,cl_factor_train):audit(m)
    for model in ('olmo1','olmo7'):
        tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/model),local_files_only=True,trust_remote_code=False)
        seen=set()
        for seed in SEEDS:
            rows=test(seed,'old')+test(seed,'new')
            samples={v['y']:v['text']for v in rows}
            seen.update(samples)
            for y,x in samples.items():
                assert tok.encode(x+' '+y,add_special_tokens=False)==tok.encode(x,add_special_tokens=False)+tok.encode(' '+y,add_special_tokens=False)
        lengths=sorted((len(tok.encode(' '+x,add_special_tokens=False)),x)for x in seen)
        print(model,len(seen),lengths[-1][0],sum(k>=20 for k,v in lengths))
        assert all(tok.decode(tok.encode(' '+x,add_special_tokens=False),clean_up_tokenization_spaces=False)==' '+x for x in seen)
    print('checked')
