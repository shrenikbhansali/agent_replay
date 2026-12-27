"""Reconstruct retained training examples and verify token balance inside every microbatch."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import random

import exp1320_e81_bird_sameslot as sql
import exp1317_e82_lcb_upgrade as py
import exp1319_e91_tabmwp_v2 as tab
from tiebench import model_path, save_json, sha256_file, hx, load_json
from . import REPORT
from .banks import load_panel
from .forecast import prior_run
from .crossover_lock import locations, SEEDS
from .overrides import HISTORIES


def sample(t, data, seed):
    rng = random.Random(seed)
    if t == "lcb":
        chosen = [r for r in data if r["kind_orig"] in ("distinct_tie", "s1_only", "s2_only")]
    else:
        key, x, y = (
            ("kind", "s1_only", "s2_only") if t == "tab" else ("k2_orig_kind", "qwen_only", "o37_only")
        )
        subsets = [[r for r in data if r[key] == v] for v in ("distinct_tie", x, y)]
        for group in subsets:
            rng.shuffle(group)
        ties, one, two = subsets
        n = min(120, len(one), len(two))
        chosen = (ties[:350] if t == "tab" else ties) + one[:n] + two[:n]
    rng.shuffle(chosen)
    return chosen


def item(t, r):
    if t == "bird":
        c, d = ("o37", "qwen3")
        return r["cands"][c], r["cands"][d], r["oks"][c], r["oks"][d]
    if t == "lcb":
        return r["code_incumbent"], r["code_anchor"], r["ok_incumbent"], r["ok_anchor"]
    return r["cand_s1"], r["cand_s2"], r["ok_s1"], r["ok_s2"]


def check(t, name, tok, schemas):
    panel = load_panel(t, "train", [])
    dev = load_panel(t, "dev", [])
    assert not set(r["id"] for r in panel.rows).intersection(r["id"] for r in dev.rows)
    overlap = len(set(panel.cluster) & set(dev.cluster))
    mode = "sql" if t == "bird" else "python"
    first = SEEDS[mode] if t != "tab" else 131901
    encode = {"bird": sql._encode, "lcb": py._encode_pair, "tab": tab._encode_pair}[t]
    size = 2 if t == "lcb" else 4
    key = {"bird": "question", "lcb": "question_content", "tab": "question"}[t]
    norm = lambda r: " ".join(r[key].lower().split())
    test = set(map(norm, dev.rows))
    index = {r["id"]: r for r in panel.rows}
    assert len(index) == len(panel.rows)

    @lru_cache(maxsize=None)
    def reconstruct(uid):
        r = index[uid]
        a, b, good_a, good_b = item(t, r)
        assert good_a or good_b
        if not good_a:
            a, b = b, a
        tie = bool(good_a and good_b)
        by_arm = [[], []]
        for x, y in ((a, b), (b, a)):
            if t == "bird":
                msgs = sql.render_sql_prompt(
                    schemas[r["db_id"]], r["db_id"], r["question"], r["evidence"], x, y
                )
            else:
                msgs = (py if t == "lcb" else tab)._render_sd(r, x, y)
            for j in (0, 1):
                response = (x, y)[j] if tie else a
                prompt, target, cut = encode(tok, msgs, response, name == "qwen3")
                assert prompt and target and not cut, (t, name, uid, len(prompt), len(target), cut)
                by_arm[j].append((tuple(prompt), tuple(target)))
        assert [v[0] for v in by_arm[0]] == [v[0] for v in by_arm[1]]
        assert sorted(v[1] for v in by_arm[0]) == sorted(v[1] for v in by_arm[1])
        assert tie or by_arm[0] == by_arm[1]
        return by_arm, tie

    results = []
    for seed in range(first, first + 3):
        chosen = sample(t, panel.rows, seed)
        rows = chosen[: len(chosen) // 4 * 4]
        seqs = [[], []]
        kinds = Counter()
        changed = 0
        for r in rows:
            uid = r["id"]
            both, tie = reconstruct(uid)
            if tie:
                kinds["ties"] += 1
                changed += int(both[0] != both[1])
            else:
                kinds["left" if item(t, r)[2] else "right"] += 1
            for j in (0, 1):
                seqs[j].extend([(uid, *x) for x in both[j]])
        proof = []
        cells = []
        for i in range(0, len(seqs[0]), size):
            st = [sorted((u, tgt) for u, _, tgt in s[i : i + size]) for s in seqs]
            assert st[0] == st[1] and len(st[0]) == size
            cells.append(hx(st[0]))
        for j, a in enumerate(("first", "last")):
            if t == "tab":
                path = prior_run(t, name, HISTORIES[a], seed)[0]
            else:
                path = locations(mode, name, a, seed - first + 1)[0]
            assert t == "bird" or path.name.endswith("__dev")
            meta = load_json(path / "complete.json")
            stats = meta["train_stats"]
            assert meta["run_id"] == path.name and meta["seed"] == seed
            if "train_bank_sha256" in stats:
                assert stats["train_bank_sha256"] in panel.hashes.values()
            digest = sha256()
            for u, p, _ in seqs[j]:
                tag = "0|" if t == "tab" else ""
                digest.update(f"{u}|{tag}{p}\n".encode())
            assert (
                digest.hexdigest()
                == stats["retained_prompt_digest" if t == "tab" else "prompt_sequence_digest"]
            )
            assert stats.get("n_trunc", stats.get("n_truncated")) == 0
            assert (
                stats[{"lcb": "n_dropped_len", "bird": "n_dropped", "tab": "n_discarded_len"}[t]] == 0
            )
            if "n_tok_out_epoch" in stats:
                assert sum(len(y) for _, _, y in seqs[j]) == stats["n_tok_out_epoch"]
            assert len(rows) // 2 == stats.get("n_steps", stats.get("n_updates"))
            proof.append(sha256_file(path / "complete.json"))
        results.append(
            dict(
                seed=seed,
                pool=len(chosen),
                retained=len(rows),
                trimmed=len(chosen) - len(rows),
                categories=dict(kinds),
                changed_pairs=changed,
                epochs=2,
                updates=len(rows) // 2,
                prompt_digest=digest.hexdigest(),
                matched_targets=hx(cells),
                unique_train=len(set(map(norm, rows))),
                overlap_stems=len(set(map(norm, rows)) & test),
                microbatches=len(cells),
                sources=proof,
            )
        )
        print(t, name, seed, dict(kinds), changed, "overlap", results[-1]["overlap_stems"], flush=True)
    return dict(
        train=panel.hashes,
        dev=dev.hashes,
        cluster_overlap=overlap,
        clusters=len(set(dev.cluster)),
        n=len(dev.rows),
        microbatch=size,
        replicas=results,
    )


def main():
    import transformers, tokenizers

    schema = sql.C2_DIR / "sql_schemas.json"
    catalog = load_json(schema)
    evidence = dict(
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        modules={s: sha256_file(m.__file__) for s, m in [("bird", sql), ("lcb", py), ("tab", tab)]},
        schemas=sha256_file(schema),
        models={},
    )
    for r in ("qwen3", "o37"):
        loc = model_path(r)
        tok = transformers.AutoTokenizer.from_pretrained(loc, local_files_only=True)
        digests = {
            k: sha256_file(loc / k)
            for k in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
            if (loc / k).exists()
        }
        evidence["models"][r] = dict(
            tokenizer=digests, studies={t: check(t, r, tok, catalog) for t in ("bird", "lcb", "tab")}
        )
    save_json(REPORT / "credit_training.json", evidence, overwrite=True)


if __name__ == "__main__":
    main()
