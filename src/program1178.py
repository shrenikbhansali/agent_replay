"""Restrict experiments to local calculations and the AppWorld API catalog."""
import ast,re,string
import program1177 as base
from program1177 import Refusal,require
base.FUNCTIONS.update('Counter defaultdict DateTime Date Time pendulum datetime re'.split())
base.METHODS.update(('most_common now parse add subtract start_of end_of time set strftime strptime '
                    'format search group to_datetime_string to_date_string to_iso8601_string').split())
def inspect_source(code,apis):
    text,calls,methods=base.inspect_source(code,apis)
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
    return text,calls,methods
def test():
    base.test()
    inspect_source('n=Counter([1,2,2]).most_common(1)\nd=DateTime.now().subtract(days=1)',set())
    for bad in ("x='{0.name}'.format(0)","x='{0:50000}'.format(2)"):
        try:inspect_source(bad,set())
        except Refusal:continue
        raise AssertionError('format rejection')
if __name__=='__main__':test()
