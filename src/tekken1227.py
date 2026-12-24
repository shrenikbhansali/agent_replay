"""Study 1223 Mistral worker with preflighted vendor BPE splits. See notes/1227_pre.md."""
import base64
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys

from bxproof import ROOT, freeze, sha, load
import extra1223 as original

OUT = ROOT/"results/program/1227"
PLAN = ROOT/"notes/1227_pre.md"
BPE = ROOT/"external/cl-data/tekken1227/tekken.json"
CHECK = OUT/"reference.json"
SHA = "c4b90a968dbc67ef3975129d0b78a2e3cbb6bea340ab9205f22e8a0308b1ffc5"
MODEL = "ms24"
TOK = ROOT/"models"/MODEL/"tokenizer.json"


def files():
    assert sha(BPE) == SHA
    local = load(ROOT/"env/ms24.json")
    assert local["revision"] == "8f4e4ef338fcc155464a42e15580e27a3bc91dd9"
    assert sha(TOK) == local["files"]["tokenizer.json"]["sha256"]
    return {**original.pins(MODEL), **{str(k.relative_to(ROOT)): sha(k) for k in (PLAN, Path(__file__), BPE)}}


def pins(model):
    assert model == MODEL
    check = load(CHECK)
    fixed = files()
    assert check["pins"] == fixed and check["passed"]
    return {**fixed, str(CHECK.relative_to(ROOT)): sha(CHECK)}


def tokenizer(model):
    from transformers import AutoTokenizer
    assert model == MODEL and sha(BPE) == SHA
    tk = AutoTokenizer.from_pretrained(str(ROOT/"models"/model), local_files_only=True,
                                       trust_remote_code=False, fix_mistral_regex=True)
    state = json.loads(tk.backend_tokenizer.pre_tokenizer.__getstate__())
    assert state["pretokenizers"][0]["pattern"]["Regex"] == load(BPE)["config"]["pattern"]
    if tk.pad_token_id is None:
        tk.pad_token = tk.eos_token
    assert len(tk) == 131072
    return tk


@contextmanager
def setup(model):
    assert model == MODEL
    with original.setup(model):
        saved = original.l.c.get_tokenizer
        try:
            original.l.c.get_tokenizer = tokenizer
            yield
        finally:
            original.l.c.get_tokenizer = saved


def engine():
    spec = importlib.util.spec_from_file_location("mistral1227", Path(original.__file__))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w.OUT, w.pins, w.setup = OUT, pins, setup
    return w


def reference():
    import tiktoken
    vendor = load(BPE)
    cfg = vendor["config"]
    n, k = cfg["default_vocab_size"], cfg["default_num_special_tokens"]
    assert (n, k, cfg["version"]) == (131072, 1000, "v7")
    special = {s["content"]: s["id"] for s in load(TOK)["added_tokens"] if s["special"]}
    assert set(special.values()) == set(range(k))
    ranks = {base64.b64decode(z["token_bytes"]): z["rank"]+k for z in vendor["vocab"][:n-k]}
    assert set(ranks.values()) == set(range(k, n))
    return tiktoken.Encoding(name="ms24_2501_v7", pat_str=cfg["pattern"], mergeable_ranks=ranks,
                             special_tokens=special, explicit_n_vocab=n)


class Observe:
    """Intercept rendered strings at the worker boundary, before tokenization or decoding."""
    def __init__(self):
        self.impl = tokenizer(MODEL)
        self.default = original.l.c.get_tokenizer(MODEL)
        self.vendor = reference()
        self.records = []

    def __getattr__(self, name):
        return getattr(self.impl, name)

    def __call__(self, texts, **kw):
        assert isinstance(texts, list) and kw == dict(add_special_tokens=False)
        result = self.impl(texts, **kw)
        other = self.default(texts, **kw).input_ids
        expected = self.vendor.encode_batch(texts, allowed_special="all", num_threads=4)
        diff = sum(a != b for a, b in zip(result.input_ids, expected, strict=True))
        changed = sum(a != b for a, b in zip(other, expected, strict=True))
        record = dict(phase=self.phase, n=len(texts), corrected_diff=diff, default_diff=changed,
                      ids=sum(map(len, expected)), content=original.hx(texts))
        print(record, flush=True)
        assert diff == 0
        self.records.append(record)
        return result


def test():
    import tokenizers
    import transformers
    import tiktoken
    lock = files()
    with original.setup(MODEL):
        observer = Observe()
        fixed = {}
        for role in (*original.SOURCE, *original.POSITION):
            observer.phase = role
            rows, stats = original.training(observer, 119301, role)
            assert rows
            for k in (("inputs", "fixed", "stats") if role in original.SOURCE else ("fixed",)):
                key = (role in original.SOURCE, k)
                assert fixed.setdefault(key, stats[k]) == stats[k]
            del rows
        for env in original.t.DOMAINS:
            observer.phase = env
            ids, seqs = original.preparation(env, observer, "base")
            assert ids and seqs
            print("ready", env, len(ids), len(seqs), flush=True)
            del seqs
        assert {r["phase"] for r in observer.records} == set(original.SOURCE+original.POSITION+tuple(original.t.DOMAINS))
        assert files() == lock
        freeze(CHECK, dict(pins=lock, passed=True, records=observer.records,
                           versions=[transformers.__version__, tokenizers.__version__, tiktoken.__version__],
                           job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
