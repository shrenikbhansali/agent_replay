"""Offline metric bindings for the 8-task TRACE protocol. Zero for missing outputs."""
from trace499 import ROOT,TASKS,sha,Path,re,os
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from functools import lru_cache
from collections import Counter
import math,sys,ast
BASE=ROOT/'external/cl-code'
WHL=ROOT/'.bench/trace500'
FILES=ROOT/'env/trace500.wheels'
SARI=BASE/'huggingface--evaluate/metrics/sari/sari.py'
PYCODE=BASE/'BeyonderXX--TRACE/evaluations/eval_Py150.py'
_REF='c13a0034a2bfd2f041c418bca1bde6401405bd8f6806947f86ce8a4e37d21486'
def deps():return [Path(__file__),FILES,SARI,PYCODE]
@lru_cache(None)
def packages():
    temp=TemporaryDirectory()
    for l in FILES.read_text().strip().splitlines():
        key,name=l.split();f=WHL/name
        assert f.parent==WHL/'wheels'and f.suffix=='.whl'and sha(f)==key
        with ZipFile(f)as z:
            assert all('..'not in Path(k).parts and not Path(k).is_absolute()for k in z.namelist())
            z.extractall(temp.name)
    sys.path.insert(0,temp.name)
    from rouge import Rouge
    from fuzzywuzzy import fuzz
    import sacrebleu
    from packaging import version
    assert fuzz.SequenceMatcher.__module__=='difflib'
    assert sha(SARI)==_REF and sacrebleu.__version__=='2.4.3'
    # Bind only the three arithmetic functions at the reviewed commit. Avoid
    # invoking load_metric or fetching third-party code as a scoring side effect.
    slots=dict(Counter=Counter,sacrebleu=sacrebleu,version=version)
    code=ast.parse(SARI.read_text())
    nodes=[x for x in code.body if isinstance(x,ast.FunctionDef)and x.name in ('normalize','SARIsent','SARIngram')]
    assert len(nodes)==3
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SARI),'exec'),slots)
    return temp,Rouge(metrics=['rouge-l']),fuzz,slots['normalize'],slots['SARIsent']
def clean_code(text):
    raw=text.replace('<NUM_LIT>','0').replace('<STR_LIT>','').replace('<CHAR_LIT>','')
    return re.sub(r'<(?:NUM|STR|CHAR)_LIT:(.*?)>',lambda m:m[1],raw,flags=re.S)
def evaluate(t,q,y,z):
    assert t in TASKS and len(z)>0
    if not y:return 0.
    if t in ('C-STANCE','FOMC','NumGLUE-cm','NumGLUE-ds'):return float(y==z)
    if t=='ScienceQA':return float(y[0]==z[0])
    temp,rouge,fuzz,normalize,sari=packages()
    if t=='MeetingBank':
        if not y.replace('.','').strip()or not z.replace('.','').strip():return 0.
        score=rouge.get_scores(z,y,avg=True)['rouge-l']['f']
    elif t=='Py150':
        a,b=clean_code(y),clean_code(z)
        score=fuzz.ratio(a,b)/100 if a and b else 0.
    else:
        assert t=='20Minuten'
        score=sari(normalize(q),normalize(y),[normalize(z)])
    assert math.isfinite(score)and 0<=score<=1+1.e-7
    return float(min(score,1.))
def test():
    samples=[
        ('FOMC','Hello','C','C',1),
        ('C-STANCE','Hello',' A','A',0),
        ('ScienceQA','Pick','A\nEntails','A\nCorrect',1),
        ('NumGLUE-cm','x','0.0','0',0),
        ('NumGLUE-ds','x','2','2',1),
        ('Py150','x','x = 0','x = <NUM_LIT>',1),
        ('Py150','x','x = 0','x = <NUM_LIT:0>',1),
        ('MeetingBank','x','work. yes','work. yes',1),
        ('MeetingBank','x','....','boring',0),
        ('20Minuten','Das ist ein Test.','Ein Test.','Ein Test.',1),
    ]
    for t,q,y,z,r in samples:
        a=evaluate(t,q,y,z)
        print(t,a)
        assert abs(a-r)<1e-6 and evaluate(t,q,'',z)==0
    print('OK',len(samples),[sha(p)[:15]for p in deps()])
if __name__=='__main__':test()
