"""395. Induce schema-independent root-clause changes from verified self-corrections.
Expressions in the edit grammar have no access to tables, columns or text literals outside the current draft.
A generated string must still be checked in the bounded SQL evaluator, including on the source example."""
from pathlib import Path
import sys,os,functools,json,collections,re,logging
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.syntax394'))
import sqlglot as sq
from sqlglot import exp
assert sq.__version__=='28.10.1'
logging.getLogger('sqlglot').setLevel(logging.ERROR)
# Constructors are syntax only. A variable contains the path and expected expression class of an input subtree.
FIELDS=('expressions','distinct','where','group','having','order','limit','offset')
ALLOW=set("""Star Distinct Count Sum Avg Min Max Round Upper Lower Length Cast Date And Or Not Null Is Boolean 
    Add Sub Mul Div Mod Neg Paren EQ NEQ GT GTE LT LTE Group Having Where Order Ordered Limit Offset Like ILike
    Between In Abs Coalesce Nullif Case If""".split())
CTORS={k:getattr(exp,k)for k in ALLOW if hasattr(exp,k)}
class Bad(ValueError):pass
def parse(s):
    if not s or len(s)>2200:return None
    try:
        rows=sq.parse(s,read='sqlite',error_level=sq.ErrorLevel.RAISE)
        if len(rows)!=1 or not isinstance(rows[0],exp.Select):return None
        root=rows[0]
        if not root.args.get('from_')or len(list(root.find_all(exp.Select)))!=1:return None
        if root.args.get('with_')or root.args.get('into'):return None
        # Internally aliases can be removed only when they have no references.
        used={x.name.lower()for x in root.find_all(exp.Column)}
        for x in list(root.find_all(exp.Alias)):
            if x.alias.lower()not in used:x.replace(x.this.copy())
        clean={x.alias_or_name.lower():x.name for x in root.find_all(exp.Table)}
        if len(clean)==len(set(clean.values()))and all(clean.values()):
            for col in root.find_all(exp.Column):
                if col.table and col.table.lower()in clean:
                    col.set('table',exp.to_identifier(clean[col.table.lower()]))
            for x in root.find_all(exp.Table):x.set('alias',None)
        if len(list(root.walk()))>168:return None
        return root
    except (ValueError,TypeError,IndexError,KeyError,RecursionError,sq.errors.SqlglotError):return None
def render(q):
    return q.sql(dialect='sqlite',comments=False,pretty=False)
def kind(x):
    return type(x).__name__
def shape(x):
    if isinstance(x,list):return ('list',*(kind(t)for t in x))
    if x is None:return ('empty',)
    return (kind(x),)
def nodes(x,path=()):
    if isinstance(x,exp.Expression):
        yield path,x
        for k,z in x.args.items():
            yield from nodes(z,path+(k,))
    if isinstance(x,list):
        for i,t in enumerate(x):yield from nodes(t,path+(i,))
def fetch(x,path,k):
    for key in path:
        if isinstance(key,int)and isinstance(x,list)and 0<=key<len(x):x=x[key]
        elif isinstance(key,str)and isinstance(x,exp.Expression)and key in x.args:x=x.args[key]
        else:raise Bad('missing')
    if kind(x)!=k:raise Bad('type')
    return x.copy()
def invent(y,index,path=()):
    if y is None or isinstance(y,bool):return ('const',y)
    if isinstance(y,list):return ('list',*(invent(a,index,path+(i,))for i,a in enumerate(y)))
    if not isinstance(y,exp.Expression):raise Bad('free value')
    if y in index:
        choices=index[y]
        p=min(choices,key=lambda t:(t!=path,t[0]!=path[0],len(t)))
        return ('get',p,kind(y))
    if isinstance(y,exp.Literal)and not y.is_string and y.this in ('0','1','2'):
        return ('number',y.this)
    if kind(y)not in CTORS:raise Bad(kind(y))
    return ('new',kind(y),tuple((k,invent(t,index,path+(k,)))for k,t in sorted(y.args.items())if t is not None))
def apply_recipe(token,x):
    a,*data=token
    if a=='const':
        assert data[0]is None or isinstance(data[0],bool)
        return data[0]
    if a=='number':
        assert data[0]in ('0','1','2')
        return exp.Literal.number(data[0])
    if a=='get':return fetch(x,*data)
    if a=='list':return [apply_recipe(t,x)for t in data]
    if a=='new':return CTORS[data[0]](**{k:apply_recipe(t,x)for k,t in data[1]})
    raise Bad('unknown operation')
def derive(x,y):
    if x is None or y is None:raise Bad('parse')
    idx=collections.defaultdict(list)
    for q in FIELDS:
        for loc,t in nodes(x.args.get(q),(q,)):idx[t].append(loc)
    changes=[]
    for k in FIELDS:
        a=x.args.get(k);b=y.args.get(k)
        if a==b:continue
        changes.append((k,shape(a),invent(b,idx,(k,))))
    if not changes:raise Bad('identity')
    if len(changes)>4:raise Bad('large')
    return tuple(changes)
def transform(x,edits):
    if x is None:return None
    try:
        for k,guard,_ in edits:
            if k not in FIELDS or shape(x.args.get(k))!=tuple(guard):return None
        updates=[(k,apply_recipe(target,x))for k,_,target in edits]
        y=x.copy()
        for k,t in updates:y.set(k,t)
        if y==x:return None
        out=render(y)
        if len(out)>2200:return None
        return out
    except (Bad,IndexError,KeyError,TypeError,AttributeError,RecursionError,sq.errors.SqlglotError):return None
def encode(rule):return json.dumps(rule,separators=(',',':'),sort_keys=True)
def fields(rule):return '+'.join(t[0]for t in rule)
def test():
    pairs=[
        ('SELECT a FROM t','SELECT DISTINCT a FROM t','SELECT b FROM u','SELECT DISTINCT b FROM u'),
        ('SELECT a, count(*) FROM t GROUP BY a','SELECT a FROM t GROUP BY a','SELECT b, count(*) FROM u GROUP BY b','SELECT b FROM u GROUP BY b'),
        ('SELECT a FROM t','SELECT COUNT(DISTINCT a) FROM t','SELECT b FROM u','SELECT COUNT(DISTINCT b) FROM u'),
        ('SELECT count(a) FROM t','SELECT COUNT(*) FROM t','SELECT count(b) FROM u','SELECT COUNT(*) FROM u'),
        ('SELECT a,b FROM t','SELECT b,a FROM t','SELECT x,y FROM u','SELECT y,x FROM u')]
    for q,y,z,out in pairs:
        code=derive(parse(q),parse(y));assert transform(parse(q),code)==render(parse(y))
        assert transform(parse(z),json.loads(encode(code)))==render(parse(out))
    for y in ["SELECT c FROM t","SELECT a FROM t WHERE a='bad'","SELECT a FROM t WHERE a=33"]:
        try:derive(parse('select a from t'),parse(y))
        except Bad:continue
        raise AssertionError(y)
    print('transfer tests',len(pairs))
if __name__=='__main__':test()
