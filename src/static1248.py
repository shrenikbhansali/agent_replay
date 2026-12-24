"""Pinned static call grammars. Model output is never evaluated or dispatched."""
import ast
from copy import deepcopy
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import urllib.request
from unittest.mock import patch

from bxproof import ROOT, sha
import fetchbfcl

WORK = ROOT/".bench/ac1248"
API = WORK/"api.json"
URL = ("https://huggingface.co/datasets/liminghao1630/API-Bank/resolve/"
       "12e8158b7628c168f07e8f31fbbe3445e99f44cf/test-data/level-1-api.json")
API_SHA = "0d3155c5495399836b5b1f1cc4eb6d5d50efa16b2734af50a016a158e9dd79bb"
CHECKER = "bfcl_eval/eval_checker/ast_eval/ast_checker.py"
CHECKER_SHA = "2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538"
SIZES = dict(simple_python=400, multiple=200)
N = dict(bfcl=600, api=399)
NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
FRAME = re.compile(r"\[\s*(\w+)\s*\((.*)\)\s*\]", re.S)
KEY = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*")
SEP = re.compile(r",\s*(?=[A-Za-z_]\w*\s*=)")
PREFIX = "API-Request:"


def fetch():
    WORK.mkdir(parents=True, exist_ok=True)
    if not API.exists():
        with urllib.request.urlopen(URL, timeout=60) as f:
            data = f.read(2_000_000)
        assert hashlib.sha256(data).hexdigest() == API_SHA
        with API.open("xb") as f:
            f.write(data)
    assert sha(API) == API_SHA


def require(ok):
    if not ok:
        raise ValueError("unsupported syntax")


def api_call(s):
    """Decode the original loose quote convention. Preserve inner list text."""
    s = s.strip()
    has_prefix = s.startswith(PREFIX)
    m = FRAME.fullmatch(s.removeprefix(PREFIX).strip())
    require(m)
    name, args = m.groups()
    require(NAME.fullmatch(name))
    require(")]" not in args and PREFIX not in args)
    args = args.strip()
    fields, pos = {}, 0
    while pos < len(args):
        k = KEY.match(args, pos)
        require(k and k[1] not in fields)
        start = k.end()
        require(start < len(args))
        quote = args[start] if args[start] in "'\"" else None
        stop, pos = len(args), len(args)
        for sep in SEP.finditer(args, start):
            if quote is None or args[start:sep.start()].rstrip().endswith(quote):
                stop, pos = sep.start(), sep.end()
                break
        v = args[start:stop].strip()
        if quote:
            require(len(v) >= 2 and v.endswith(quote))
            v = v[1:-1]
            if not (v.startswith("[") and v.endswith("]")):
                require(not re.search(r"(?<!\\)"+re.escape(quote), v))
        else:
            require(re.fullmatch(r"[^,'\"()\[\]{}]+", v))
        fields[k[1]] = v
    return name, fields, has_prefix


def value(node, depth=0):
    require(depth < 16)
    if isinstance(node, ast.Constant):
        v = node.value
        require(v is None or type(v) in (int, str, bool, float))
        require(type(v) != float or math.isfinite(v))
        return v
    if isinstance(node, ast.UnaryOp):
        require(isinstance(node.operand, ast.Constant) and isinstance(node.op, (ast.UAdd, ast.USub)))
        v = value(node.operand, depth+1)
        require(type(v) in (int, float))
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, (ast.List, ast.Tuple)):
        return [value(x, depth+1) for x in node.elts]
    if isinstance(node, ast.Dict):
        items = {}
        for k, x in zip(node.keys, node.values, strict=True):
            key = value(k, depth+1)
            require(type(key) is str and key not in items)
            items[key] = value(x, depth+1)
        return items
    raise ValueError("nonliteral argument")


def bf_call(s):
    fenced = re.fullmatch(r"\x60{3}(?:python|py)?\s*\n(.*)\n\s*\x60{3}", s, re.S)
    if fenced:
        s = fenced[1].strip()
    root = ast.parse(s, mode="eval").body
    require(sum(1 for _ in ast.walk(root)) <= 1536)
    wrapped = isinstance(root, ast.List)
    if wrapped:
        require(len(root.elts) == 1)
        root = root.elts[0]
    require(isinstance(root, ast.Call) and not root.args)
    func = root.func
    while isinstance(func, ast.Attribute):
        func = func.value
    require(isinstance(func, ast.Name))
    name = ast.get_source_segment(s, root.func)
    require(name and NAME.fullmatch(name))
    kwargs = {}
    for x in root.keywords:
        require(x.arg is not None and x.arg not in kwargs)
        kwargs[x.arg] = value(x.value)
    return name, kwargs, bool(wrapped and not fenced and s.endswith("]"))


def forbidden(*args, **kwargs):
    raise RuntimeError("non-Python grader forbidden")


@functools.cache
def checker():
    # Import the reviewed Python checker file in isolation, without importing
    # server, model, authentication or non-Python evaluation dependencies.
    with fetchbfcl.archive() as z:
        source = z.read(CHECKER)
    assert hashlib.sha256(source).hexdigest() == CHECKER_SHA
    language = SimpleNamespace(PYTHON="Python", JAVA="Java", JAVASCRIPT="JavaScript")
    optional = {
        "constants.enums": dict(Language=language),
        "constants.model_config": dict(MODEL_CONFIG_MAPPING={"local": SimpleNamespace(underscore_to_dot=False)}),
        "constants.type_mappings": dict(JAVA_TYPE_CONVERSION={}, JS_TYPE_CONVERSION={}),
    }
    for x in ("java_type_converter", "js_type_converter"):
        optional["eval_checker.ast_eval.type_convertor."+x] = {x: forbidden}
    modules = {}
    for name, fields in optional.items():
        full = "bfcl_eval."+name
        modules[full] = ModuleType(full)
        vars(modules[full]).update(fields)
    with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, modules):
        path = Path(d)/"checker.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("bf_python_1248", path)
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
    return obj.ast_checker, language.PYTHON


def source():
    assert sha(API) == API_SHA
    api = json.loads(API.read_bytes())
    rows = dict(bfcl=[], api=[])
    with fetchbfcl.archive() as z:
        for category, n in SIZES.items():
            def read_answers(prefix):
                file = "bfcl_eval/data/"+prefix+"BFCL_v4_"+category+".json"
                return [json.loads(line) for line in z.read(file).splitlines()]
            problems, answers = read_answers(""), read_answers("possible_answer/")
            truth = {y["id"]: y["ground_truth"] for y in answers}
            assert len(set(x["id"] for x in problems)) == len(problems) == len(answers) == len(truth) == n
            for p in problems:
                key = p["id"]
                [[q]] = p["question"]
                assert q["role"] == "user"
                [call] = truth[key]
                (name,) = call
                assert name in [x["name"] for x in p["function"]]
                rows["bfcl"].append(dict(cat=category, q=q["content"], tools=p["function"], key=key,
                                         target=truth[key], name=name))
    for row in api:
        name, args, fmt = api_call(row["expected_output"])
        assert fmt
        rebuilt = PREFIX+" ["+name+"("+", ".join(k+"='"+v+"'" for k, v in args.items())+")]"
        assert rebuilt == row["expected_output"]
        rows["api"].append(dict(cat="api", q=row["input"], tools=row["instruction"],
                                key=[row["file"], row["id"]], name=name, args=args,
                                target=row["expected_output"]))
    assert {k: len(v) for k, v in rows.items()} == N
    assert len({x["key"][0] for x in rows["api"]}) == 212
    return rows


def correct(row, name, kwargs):
    if row["cat"] == "api":
        return name == row["name"] and kwargs == row["args"]
    grade, lang = checker()
    return bool(grade(deepcopy(row["tools"]), [{name: deepcopy(kwargs)}], deepcopy(row["target"]),
                      lang, row["cat"], "local")["valid"])


def evaluate(row, text, done=True):
    text = text.strip()
    empty = (False, False, False, False, False, False)
    if not done or not text or len(text) > 8192:
        return empty
    api = row["cat"] == "api"
    try:
        name, kw, fmt = (api_call if api else bf_call)(text)
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return empty
    error = False
    try:
        ok = correct(row, name, kw)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError, OverflowError):
        ok, error = False, True
    strict = text == row["target"] if api else fmt and ok
    return ok, True, name == row["name"], fmt, strict, error


def controls():
    counts = {}
    for env, rows in source().items():
        positive = strict = 0
        errors = []
        for i, row in enumerate(rows):
            name = row["name"]
            if env == "api":
                kw, sample = row["args"], row["target"]
                assert evaluate(row, sample.removeprefix(PREFIX)) == (True, True, True, False, False, False)
            else:
                def representative(x):
                    if isinstance(x, dict):
                        return {k: v[0] for k, v in x.items() if v[0] != ""}
                    if isinstance(x, list):
                        return [representative(v) for v in x]
                    return x
                params = next(x for x in row["tools"] if x["name"] == name)["parameters"]
                kw = {k: representative(next(t for t in v if t != ""))
                      for k, v in row["target"][0][name].items() if v[0] != "" or k in params["required"]}
                sample = "["+name+"("+", ".join(k+"="+repr(v) for k, v in kw.items())+")]"
            if not correct(row, name, kw):
                errors.append(i)
            else:
                positive += 1
            assert not correct(row, name, dict(kw, impossible_key_1248=0))
            assert not correct(row, "impossible_name_1248", kw)
            strict += int(evaluate(row, sample)[4])
            assert not evaluate(row, sample, False)[0] and not evaluate(row, sample+sample)[1]
        counts[env] = dict(n=len(rows), accepted=positive, strict=strict, failures=errors)
    for s in ("[foo(a=bar())]", "[foo(a=1,a=1)]", "[(f())()]", "[foo(a=[x for x in t])]",
              "[foo(**kwargs)]", "[foo(a={'x':1,'x':1})]", "[f(x=1+2)]", "[foo(), bar()]"):
        try:
            bf_call(s)
        except ValueError:
            continue
        raise AssertionError("unsafe structure parsed")
    return counts


if __name__ == "__main__":
    os.umask(0o077)
    fetch()
    print(controls())
