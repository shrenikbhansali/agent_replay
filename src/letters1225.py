"""Study 1225. Use an explicit answer prefix and letter options on the complete 1224 inventories."""
import importlib.util
import os
from pathlib import Path
import sys

from bxproof import ROOT, sha, tasks
import choices1224 as c
import decide1224 as digits

PLAN = ROOT/"notes/1225_pre.md"
OUT = ROOT/"results/program/1225"
PREFIX = "The answer is"
OPTIONS = "ABCDEFGHIJ"
SYSTEM = "Solve the multiple-choice problem. The letters identify the options."


def letter_token_ids(tk):
    ids = [tk.encode(" "+ch, add_special_tokens=False) for ch in OPTIONS]
    assert all(len(x) == 1 and tk.decode(x) == " "+q for x, q in zip(ids, OPTIONS, strict=True))
    assert len({v[0] for v in ids}) == 10
    return [v[0] for v in ids]


def message(task, name, pair):
    labels = [OPTIONS[i]+". "+x for i, x in enumerate(task["options"])]
    text = task["question"]+"\n\n"+"\n".join(labels)
    if name != "none":
        sign = 1 if name[:2] == "oq" else -1
        roles = ("another solver",)*2
        if name in digits.DUAL:
            roles = tuple("solver "+q for q in ("AB" if name[-1] == "A" else "BA"))
        for solver, answer in list(zip(roles, pair, strict=True))[::sign]:
            draft = OPTIONS[answer] if answer >= 0 else digits.MISSING
            text += digits.t.FIELD.replace("another solver", solver)+draft
    text += "\n\nReturn the letter of the correct option."
    return [dict(role="system", content=SYSTEM), dict(role="user", content=text)]


def render(tk, env, items, offers, names):
    vocab = letter_token_ids(tk)
    assert len(items) == digits.N[env]
    pairs = list(zip(*(offers[m] for m in digits.MODELS), strict=True)) if offers else [None]*len(items)
    views, observed = {}, {}
    for name in names:
        text = [digits.l.chat(tk, message(q, name, pair))+PREFIX for q, pair in zip(items, pairs, strict=True)]
        seq = tk(text, add_special_tokens=False).input_ids
        assert len(seq) == len(items)
        for j in (0, len(seq)//2, len(seq)-1):
            for k in range(len(items[j]["options"])):
                assert tk.encode(text[j]+" "+OPTIONS[k], add_special_tokens=False) == seq[j]+[vocab[k]]
        views[name] = seq
        del text
    # A draft is a bare letter after a linebreak. It is a separate code from the
    # space-prefixed letter of the answer. Label flips must never change the offer.
    for x, y in (("oqA", "oqB"), ("qoA", "qoB"), ("oq", "qo")):
        if x not in names:
            continue
        for r, s, pair in zip(views[x], views[y], pairs, strict=True):
            if y == "qo" and -1 in pair:
                continue
            assert len(r) == len(s)
            diff = [(i, j) for i, j in zip(r, s, strict=True) if i != j]
            if y == "qo" and pair[0] == pair[1]:
                assert not diff
                continue
            assert len(diff) == 2 and diff[0] == diff[1][::-1]
            if y == "qo":
                if pair not in observed:
                    assert [tk.decode([token]) for token in diff[0]] == [OPTIONS[k] for k in pair]
                assert observed.setdefault(pair, diff[0]) == diff[0]
            else:
                assert set(diff[0]) == set(vocab[:2])
    valid = [max(map(len, each))+1 <= 4096 for each in zip(*views.values(), strict=True)]
    sizes = [len(z["options"]) for z in items]
    spec = dict(n=len(items), max_len=max(max(map(len, g)) for g in views.values()),
                passed=sum(valid), lengths=c.hx(sizes), covered=c.hx(valid), ids=vocab)
    return views, valid, sizes, spec


def engine():
    """Load the frozen 1224 worker in an isolated module with a new interface and output location."""
    spec = importlib.util.spec_from_file_location("letter_decisions", Path(digits.__file__))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w.OUT = OUT
    w.BANK = c.DATA/"letters.json"
    w.PROOF = OUT/"solvers.json"
    w.PAIRED = OUT/"solvers_checked.json"
    w.render, w.allowed = render, letter_token_ids
    inherited = w.pins
    def pins(family, role):
        files = [PLAN, Path(__file__), digits.PROOF, digits.PAIRED]
        return {**inherited(family, role), **{w.e.localpath(p): sha(p) for p in files}}
    def jobs(tags, name):
        assert name == "decide1224"
        return tasks(tags, "letters1225")
    w.pins, w.tasks = pins, jobs
    return w


if __name__ == "__main__":
    os.umask(0o077)
    cmd = sys.argv[1]
    reader = engine()
    if cmd == "test":
        reader.test(sys.argv[2], len(sys.argv) > 3)
    elif cmd == "run":
        reader.run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif cmd == "check":
        reader.run(sys.argv[3:], sys.argv[2], True)
    elif cmd in ("solvers", "repeat"):
        reader.solvers(sys.argv[2:], cmd == "repeat")
    else:
        raise ValueError(cmd)
