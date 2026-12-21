"""Local mock retail tools on fresh fixture copies. No online customer, app or store."""
from catalog488 import SRC,OUT,ROOT,DOC,REV,read,write,sha,roster,Path
from typing import Any,Dict,List
from functools import lru_cache
from collections import Counter
from copy import deepcopy
import ast,hashlib,importlib.util,json,math,operator,os,re,sys
READY=OUT/'ready.json'
MUTATE=frozenset({'cancel_pending_order','exchange_delivered_order_items','modify_pending_order_address',
                  'modify_pending_order_items','modify_pending_order_payment','modify_user_address','return_delivered_order_items'})
ALLOWED=MUTATE|{'think','transfer_to_human_agents','calculate','get_user_details','get_order_details',
          'get_product_details','find_user_id_by_name_zip','find_user_id_by_email','list_all_product_types'}
END='transfer_to_human_agents'
def compact(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def tuples(x):
    if isinstance(x,dict):return tuple((k,tuples(v))for k,v in sorted(x.items()))
    if isinstance(x,list):return tuple(tuples(z)for z in x)
    if isinstance(x,set):return tuple(sorted(tuples(z)for z in x))
    return x
def state(x):return hashlib.sha256(str(tuples(x)).encode()).hexdigest()
def calc(data,expression):
    binary={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    unary={ast.UAdd:operator.pos,ast.USub:operator.neg}
    def visit(t):
        if type(t)is ast.Constant and type(t.value)in (int,float):v=t.value
        elif type(t)is ast.BinOp and type(t.op)in binary:v=binary[type(t.op)](visit(t.left),visit(t.right))
        elif type(t)is ast.UnaryOp and type(t.op)in unary:v=unary[type(t.op)](visit(t.operand))
        else:raise ValueError()
        if not math.isfinite(v)or abs(v)>1.e14:raise ValueError()
        return v
    try:
        if not isinstance(expression,str)or not re.fullmatch(r'[0-9+*/.() -]{1,112}',expression):raise ValueError()
        return str(round(float(visit(ast.parse(expression.strip(),mode='eval').body)),2))
    except Exception:return 'Error: unsupported arithmetic'
def import_local(name,p):
    spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec)
    assert name not in sys.modules
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
def verified_file(p):
    rel=str(p.relative_to(SRC.parents[2]))
    assert spec()['source'][rel]==sha(p),rel
    return p
@lru_cache(maxsize=1)
def spec():return roster()
@lru_cache(maxsize=1)
def tools():
    assert spec()['rev']==REV
    base=import_local('tau_bench.envs.tool',verified_file(SRC.parent/'tool.py'))
    table={}
    for name in sorted(ALLOWED):
        p=verified_file(SRC/'tools'/(name+'.py'))
        unit=ast.parse(p.read_bytes())
        [cls]=[t for t in unit.body if isinstance(t,ast.ClassDef)]
        if name=='calculate':
            # Never import or execute the upstream calculator. Read its static argument spec only.
            [declaration]=[x for x in cls.body if isinstance(x,ast.FunctionDef)and x.name=='get_info']
            [ret]=[x for x in declaration.body if isinstance(x,ast.Return)]
            info=ast.literal_eval(ret.value);fn=calc
        else:
            # Load only pinned, reviewed single-file implementations. Do not import the benchmark driver.
            assert all(isinstance(t,(ast.ClassDef,ast.Import,ast.ImportFrom))for t in unit.body)
            assert {n.func.id for n in ast.walk(unit)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)}<={
                'abs','dict','len','round','sorted','zip'}
            assert {n.attr for n in ast.walk(unit)if isinstance(n,ast.Attribute)}<={'append','count','dumps','extend','items','lower','values'}
            that=getattr(import_local('mock488_'+name,p),cls.name)
            assert issubclass(that,base.Tool)
            info=that.get_info();fn=that.invoke
        assert info['function']['name']==name
        table[name]=(fn,info['function'])
    return table
@lru_cache(maxsize=1)
def template():
    return {k:read(verified_file(SRC/'data'/(k+'.json')))for k in ('users','products','orders')}
def reset():return deepcopy(template())
def invoke(db,name,kw):
    if not isinstance(name,str)or name not in ALLOWED:return 'Unknown action'
    if not isinstance(kw,dict)or len(kw)>20 or 'data'in kw:return 'Error: action arguments'
    try:
        if len(compact(kw))>5000:return 'Error: arguments too long'
        result=tools()[name][0](data=db,**kw)
        return result if isinstance(result,str)else json.dumps(result)
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,AssertionError,ArithmeticError)as e:
        return 'Error: '+str(e)
def policy():return verified_file(SRC/'wiki.md').read_text()
def inputs():return {p.name:sha(p)for p in [Path(__file__),DOC,ROOT/'src/catalog488.py']}
def checked():
    z=read(READY);assert z['files']==inputs();return z
def validate():
    registry=tools();assert len(registry)==16 and len(MUTATE)==7
    original=reset();sig=state(original)
    target=next(o for o,r in original['orders'].items()if r['status']=='pending')
    owner=original['orders'][target]['user_id'];u=original['users'][owner]
    assert invoke(original,'find_user_id_by_email',{'email':u['email']})==owner
    assert invoke(original,'find_user_id_by_name_zip',dict(**u['name'],zip=u['address']['zip']))==owner
    assert json.loads(invoke(original,'get_order_details',{'order_id':target}))==original['orders'][target]
    assert json.loads(invoke(original,'get_user_details',{'user_id':owner}))==u
    assert invoke(original,'cancel_pending_order',dict(order_id=target,reason='invalid')).startswith('Error:')
    assert invoke(original,'cancel_pending_order',dict(order_id='not-an-order',reason='no longer needed')).startswith('Error:')
    assert invoke(original,'calculate',dict(expression='4+2*(3-1)'))=='8.0'
    for q in ('1/0','2**4','a','1'*120,'x()'):assert invoke(original,'calculate',dict(expression=q)).startswith('Error:')
    assert state(original)==sig
    after=[]
    for trial in range(3):
        db=reset();kw=dict(order_id=target,reason='ordered by mistake')
        assert state(db)==sig
        assert not invoke(db,'cancel_pending_order',kw).startswith('Error:')
        changed=state(db);assert changed!=sig and db['orders'][target]['status']=='cancelled'
        assert invoke(db,'cancel_pending_order',kw).startswith('Error:')and state(db)==changed
        after.append(changed)
    assert len(set(after))==1 and state(template())==sig
    print('verified',write(READY,dict(files=inputs(),start=sig,after=after[0],tools=sorted(registry),counts={k:len(v)for k,v in original.items()},
           policy_words=len(policy().split()),repeats=3)))
if __name__=='__main__':
    os.umask(0o077);validate()
