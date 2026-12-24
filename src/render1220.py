"""Rebuild the math bank using each generator's actual chat template, including Qwen's mode."""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import sys

import propose1220 as p
from propose1220 import a, m, l, hx, sha, ROOT, OUT, tasks, confirm, freeze, load

MODE = OUT/"render_checked.json"


@contextmanager
def by_model():
    """Dispatch only rendering in a CPU process that reconstructs several models together."""
    assert not os.environ.get("SLURM_JOB_GPUS")
    original = l.chat

    def render(tk, problem):
        model = Path(tk.name_or_path).name
        assert model in p.MODELS
        if model == "qwen3":
            return tk.apply_chat_template(l.messages(problem), tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
        return original(tk, problem)
    try:
        l.chat = render
        yield
    finally:
        l.chat = original


def rebuild(tags):
    results = {}
    prompts = [m.prompt(row["question"]) for row in m.resources()[0]]
    for t in tasks(tags, "propose1220"):
        model, _ = p.parse(t["args"])
        info, _ = confirm(OUT, t)
        tk = l.c.get_tokenizer(model)
        initial = hx(l.inputs(tk, prompts))
        with by_model():
            actual = hx(l.inputs(tk, prompts))
        assert actual == info["metrics"]["prompts"]
        assert (actual != initial) == (model == "qwen3")
        results[model] = dict(original_job=t["job"], default=initial, verified=actual)
        print(model, "default matches", initial == actual, "actual matches", True, flush=True)
    assert set(results) == set(p.MODELS)
    with by_model():
        p.bank(tags)
    paths = [Path(p.__file__), Path(__file__), ROOT/"src/qwen_panel.py"]
    record = dict(models=results, sources={str(k.relative_to(ROOT)): sha(k) for k in paths})
    if p.CHECK.exists():
        prev = load(OUT/"render.json")
        stamp = load(p.CHECK)
        assert prev.pop("job") == load(p.INDEX)["job"] != stamp["job"]
        assert prev == record
        freeze(MODE, dict(**record, job=stamp["job"], receipt=sha(OUT/"render.json")))
    else:
        freeze(OUT/"render.json", dict(**record, job=load(p.INDEX)["job"]))


if __name__ == "__main__":
    os.umask(0o077)
    rebuild(sys.argv[1:])
