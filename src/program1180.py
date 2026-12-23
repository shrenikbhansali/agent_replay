"""Allow local data transformations and calls to documented simulated APIs, then canonicalize."""
import ast,re,string
SYNTAX=set(('Module Expr Assign AugAssign Delete For If Break Continue Pass '
    'Call keyword Name Load Store Del Attribute Subscript Slice Constant List Tuple Set Dict '
    'ListComp SetComp DictComp GeneratorExp comprehension Lambda arguments arg '
    'JoinedStr FormattedValue BinOp BoolOp UnaryOp Compare IfExp '
    'USub UAdd Not And Or BitOr BitAnd Eq NotEq In NotIn Is IsNot Lt Gt LtE GtE '
    'Add Sub Div Mult Mod FloorDiv Starred').split())
FUNCTIONS=set(('int str float bool list set dict tuple sorted reversed zip enumerate all any '
               'len min max next round sum abs range isinstance print filter map').split())
METHODS=set(('get items keys values append extend update add discard remove pop sort copy '
    'strip lstrip rstrip lower upper title capitalize casefold split rsplit splitlines '
    'join replace startswith endswith find index count isdigit isalpha isalnum '
    'intersection union difference issubset issuperset isdisjoint').split())
class Refusal(ValueError):pass
def require(cond,tag):
    if not cond:raise Refusal(tag)
FUNCTIONS.update('Counter defaultdict DateTime Date Time pendulum datetime re'.split())
METHODS.update(('most_common now parse add subtract start_of end_of time set strftime strptime '
                'format search group to_datetime_string to_date_string to_iso8601_string').split())
CALENDAR=set('year month day hour minute second days weekday day_of_week day_of_year'.split())

def inspect_source(code,apis):
    require(isinstance(code,str)and 0<len(code)<=15000,'size')
    try:tree=ast.parse(code,mode='exec')
    except (SyntaxError,RecursionError,ValueError):raise Refusal('syntax')
    nodes=list(ast.walk(tree))
    require(len(nodes)<=3200,'nodes')
    assigned={node.id for node in nodes if isinstance(node,ast.Name)and isinstance(node.ctx,ast.Store)}
    assigned.update(node.arg for node in nodes if isinstance(node,ast.arg))
    require(not assigned.intersection(FUNCTIONS|{'apis'}),'overwrite')
    called=[];methods=[];api_nodes=set()
    for node in nodes:
        kind=type(node).__name__
        require(kind in SYNTAX,'node_'+kind)
        if isinstance(node,ast.Constant):
            require(type(node.value)in (type(None),str,int,float,bool),'literal')
            if isinstance(node.value,(int,float)):require(abs(node.value)<=1e14,'magnitude')
            if isinstance(node.value,str):require(len(node.value)<4200,'string')
        if isinstance(node,ast.Name):
            require(not node.id.startswith('_'),'hidden')
            require(node.id in assigned or node.id in FUNCTIONS or node.id=='apis','unavailable_variable')
        if isinstance(node,ast.keyword):require(node.arg is not None and not node.arg.startswith('_'),'keyword')
        if isinstance(node,ast.FormattedValue):require(node.format_spec is None,'format_spec')
        if isinstance(node,ast.BinOp)and isinstance(node.op,ast.Mult):
            for child in (node.left,node.right):
                if isinstance(child,ast.Constant):
                    require(isinstance(child.value,(int,float))and abs(child.value)<=10000,'multiplier')
                require(not isinstance(child,(ast.List,ast.Tuple)),'repetition')
        if not isinstance(node,ast.Call):continue
        f=node.func
        if isinstance(f,ast.Name):
            require(f.id in FUNCTIONS,'call')
            if f.id=='range':
                for arg in node.args:
                    require(isinstance(arg,ast.Constant)and type(arg.value)==int and abs(arg.value)<=2048,'range')
            continue
        require(isinstance(f,ast.Attribute),'dynamic_call')
        if isinstance(f.value,ast.Attribute)and isinstance(f.value.value,ast.Name)and f.value.value.id=='apis':
            endpoint=f.value.attr+'.'+f.attr
            require(endpoint in apis and not any(k.startswith('_')for k in endpoint.split('.')),'undocumented')
            api_nodes.update((id(f),id(f.value),id(f.value.value)));called.append(endpoint)
        else:
            require(f.attr in METHODS,'unsupported_method')
            api_nodes.add(id(f));methods.append(f.attr)
    for node in nodes:
        if isinstance(node,ast.Attribute):
            require(not node.attr.startswith('_')and (id(node)in api_nodes or node.attr in CALENDAR),'attribute')
        if isinstance(node,ast.Name)and node.id=='apis':require(id(node)in api_nodes,'bare_apis')
    require(len(called)<=64,'calls')
    text=ast.unparse(tree)
    require(ast.dump(tree)==ast.dump(ast.parse(text)),'roundtrip')
    for x in ast.walk(ast.parse(text)):
        if not isinstance(x,ast.Call)or not isinstance(x.func,ast.Attribute):continue
        f=x.func
        if f.attr=='format':
            require(isinstance(f.value,ast.Constant)and isinstance(f.value.value,str),'format')
            try:fields=list(string.Formatter().parse(f.value.value))
            except ValueError:raise Refusal('format')
            for _,name,spec,conversion in fields:
                if name is None:continue
                require((name==''or name.isdigit()or name.isidentifier())and not name.startswith('_'),'format')
                require(len(spec)<=10 and not any(v in spec for v in '{}')and conversion in (None,'s'),'format')
                for literal in re.findall(r'\d+',spec):require(int(literal)<=512,'format')
        if f.attr=='search'and isinstance(f.value,ast.Name)and f.value.id=='re':
            require(x.args and isinstance(x.args[0],ast.Constant)and isinstance(x.args[0].value,str)
                    and len(x.args[0].value)<200,'pattern')
    return text,called,methods
def test():
    docs={'demo.list_items','demo.finish'}
    good="rows=apis.demo.list_items()\nused=[x['id'] for x in rows if x.get('active')]\napis.demo.finish(answer=str(len(used)))"
    assert inspect_source(good,docs)[1]==['demo.list_items','demo.finish']
    for bad in ('while True: pass','apis.demo.other()','apis.demo','unknown(0)','import io','open("f")',
                'for k in range(99999999): print(k)','def f(): pass','2**100','x=api','x=apis'):
        try:inspect_source(bad,docs)
        except Refusal:continue
        raise AssertionError('rejection test failed')
    inspect_source("d=DateTime.now().subtract(days=1)\na=d.year",set())
    print('restricted program and calendar checks passed')
if __name__=='__main__':test()
