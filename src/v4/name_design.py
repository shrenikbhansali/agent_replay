"""Paired prompt and training design for the assigned-name study. No model imports."""

from collections import Counter
import numpy as np

from tiebench import hx, load_json, model_path, sha256_file
from . import ROOT, RUN
from .crossover_lock import SPLITS
from .banks import load_panel
from .check_credit import sample, item, sql, py

PROTOCOL = "8f6b6d064983a3b9119fc6a7d575315101ad8bb79a06876057e5fe428192abf2"
SEEDS = (141201, 141202, 141203)
NAMES = {"sql": ("OLMo-3", "Qwen3"), "python": ("OLMo-3", "Phi-4")}
PAIR = {"sql": ("o37", "qwen3"), "python": ("o37", "phi14")}
ARMS = ("N0", "N1", "Front", "base")
READERS = ("qwen3", "o37", "q314")
# Position of solver 0, position of label 0 (zero indexed).
GRID = ((0, 0), (1, 0), (0, 1), (1, 1))
VIEWS = ("solo", "plain0", "plain1") + tuple(f"s{s}n{n}" for s, n in GRID)
FIT = {
    "sql": "883cfca4047971961352f90c7967427602fabdf8c0005c0810901b0cdbd65d5e",
    "python": "f2d6247a13dc51afef19c7d09666203c42e99b9eb7f9648ab6b109d4c69d8771",
}


def station(mode, reader, arm, seed):
    assert mode in SPLITS and reader in READERS and arm in ARMS and seed in SEEDS
    assert arm != "base" or seed == SEEDS[0]
    assert sha256_file(ROOT / "prereg/v4_name_credit.md") == PROTOCOL
    directory = RUN / "names" / f"{mode}_{reader}_{arm}_{seed}"
    m = model_path(reader)
    identity = {
        k: sha256_file(m / k)
        for k in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        if (m / k).exists()
    }
    return directory, dict(
        mode=mode,
        reader=reader,
        arm=arm,
        seed=seed,
        protocol=PROTOCOL,
        identity=identity,
        probe=False,
        budget=(16000 if reader == "q314" else 24000),
        batch=(16 if reader == "q314" else 32),
        limit=8192,
        cap=(224 if mode == "sql" else 640),
    )


def tag_messages(mode, r, text, solver_slot, tag_slot, catalog):
    """Candidate and tag order are specified without seeing their grades."""
    from exp1307_nonpos_and_dose import render_sql_prompt

    assert len(text) == 2 and solver_slot in (0, 1) and tag_slot in (None, 0, 1)
    x, y = text if solver_slot == 0 else text[::-1]
    a, b = (None, None) if tag_slot is None else NAMES[mode][:: 1 - 2 * tag_slot]
    if mode == "sql":
        return render_sql_prompt(
            catalog[r["db_id"]], r["db_id"], r["question"], r["evidence"], x, y, a, b
        )
    messages = py._render_sd(r, x, y)
    if tag_slot is not None:
        fence = chr(96) * 3
        for i, (z, tag) in enumerate(((x, a), (y, b)), 1):
            body = f"\n{fence}python\n{z.strip()}\n{fence}"
            old = f"Candidate {i}:" + body
            assert messages[1]["content"].count(old) == 1
            messages[1]["content"] = messages[1]["content"].replace(
                old, f"Candidate {i} (Source: {tag}):" + body
            )
    return messages


def credit(arm, passed, s, n):
    assert arm in ARMS[:-1] and any(passed) and (s, n) in GRID
    if not all(passed):
        return 0 if passed[0] else 1
    # XOR is 0 when the two left-right orders agree.
    return {"N0": s ^ n, "N1": 1 ^ s ^ n, "Front": s}[arm]


def encode(tok, reader, messages):
    opts = {"enable_thinking": False} if reader in ("qwen3", "q314") else {}
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **opts)


def response(tok, mode, answer):
    if mode == "python":
        fence = chr(96) * 3
        answer = f"{fence}python\n{answer.strip()}\n{fence}"
    assert answer and tok.eos_token_id is not None
    return tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]


def training(cfg, tok):
    mode = cfg["mode"]
    key = "bird" if mode == "sql" else "lcb"
    data = load_panel(key, "train", [])
    assert list(data.hashes.values()) == [FIT[mode]]
    schema = sql.C2_DIR / "sql_schemas.json"
    catalog = load_json(schema) if key == "bird" else None
    chosen = sample(key, data.rows, cfg["seed"])
    chosen = chosen[: len(chosen) // 2 * 2]
    assert len(chosen) == (520 if key == "bird" else 216)
    assert len({r["id"] for r in chosen}) == len(chosen)
    rows = []
    singles = []
    groups = []
    counts = Counter()
    largest = 0
    for r in chosen:
        x, y, a, b = item(key, r)
        if key == "lcb":
            assert (r["incumbent_key"], r["anchor_key"]) == PAIR[mode]
        tgt = [response(tok, mode, z) if yes else None for z, yes in ((x, a), (y, b))]
        assert a or b
        if a and b:
            assert tgt[0] != tgt[1], r["id"]
        counts["tie" if a and b else ("solo0" if a else "solo1")] += 1
        pids = []
        arms = {k: [] for k in ARMS[:-1]}
        for i, (s, n) in enumerate(GRID):
            msg = tag_messages(mode, r, (x, y), s, n, catalog)
            p = encode(tok, cfg["reader"], msg)
            pids.append(hx(p))
            for arm, choices in arms.items():
                t = tgt[credit(arm, (a, b), s, n)]
                choices.append(hx(t))
                largest = max(largest, len(p) + len(t))
                if arm == cfg["arm"]:
                    rows.append((p, t))
        assert len(set(pids)) == 4
        if not a or not b:
            assert len(set(sum(arms.values(), []))) == 1
            singles.append((r["id"], pids, arms["N0"]))
        for i in (0, 2):
            group = sorted(arms["N0"][i : i + 2])
            assert all(sorted(v[i : i + 2]) == group for v in arms.values())
            groups.append((r["id"], pids[i : i + 2], group))
    assert len(rows) == 4 * len(chosen) and largest <= cfg["limit"], (len(rows), largest)
    meta = dict(
        n=len(rows),
        steps=len(rows) // 8,
        max_input=largest,
        retained=hx([r["id"] for r in chosen]),
        groups=hx(groups),
        fixed=hx(singles),
        n_types=dict(counts),
        schema=sha256_file(schema) if catalog else None,
        source=FIT[mode],
    )
    return rows, meta


def sample_bank(t):
    from .crossover import ids

    if t == "apps":
        from .apps_generate import panel

        p = panel(PAIR["python"])
        catalog = None
        examples = p.rows
        mode = "python"
    else:
        from .published import panel, public

        p = panel(t)
        data = public(t)
        assert ids(p) == [g["id"] for g in data["goals"]]
        examples = []
        for g in data["goals"]:
            q, _, hint = g["q"].partition("\nEvidence\n")
            examples.append(dict(db_id=g["db"], question=q, evidence=hint))
        catalog = data["catalog"]
        mode = "sql"
    a, b = PAIR[mode]
    ix = np.flatnonzero(p.ok[a] != p.ok[b]).tolist()
    assert len(ix) == {"bird": 460, "spider": 305, "apps": len(ix)}[t] and len(ix) > 0
    return p, examples, catalog, ix


def prompts(t, data):
    from .crossover import write_prompts

    p, examples, catalog, ix = data
    k, solo = next(write_prompts(t, p))
    assert k == "solo"
    yield k, [solo[i] for i in ix]
    mode = "python" if t == "apps" else "sql"
    a, b = PAIR[mode]
    for s, n in ((0, None), (1, None), *GRID):
        name = f"plain{s}" if n is None else f"s{s}n{n}"
        yield (
            name,
            [
                tag_messages(mode, examples[i], (p.proposals[a][i], p.proposals[b][i]), s, n, catalog)
                for i in ix
            ],
        )
