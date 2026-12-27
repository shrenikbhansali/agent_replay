"""Build training-only lexical directions for the free-output checks."""

import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import uf_free as free
from . import uf_design as d
from . import uf_lexical as lex
from . import hidden_generation as gen
from . import NEW

PATH = NEW / "hidden/free_weights.npz"
LOCK = free.PUBLIC / "lexical_directions.json"


def signed(data, idf, keys):
    """Give a signed contribution to each side in the original stored order."""
    assert keys.ndim == 2 and len(data) == 2 * len(keys)
    w = np.zeros((keys.shape[1], len(idf)))
    for i, tokens in enumerate(data):
        ids, value = lex.document(tokens, idf)
        w[:, ids] += keys[i // 2, :, None] * value[None, :] * (1 if i % 2 == 0 else -1)
    return w / len(keys)


def build():
    import orjson

    free.data.verify()
    assert sha256_file(free.data.LOCK) == free.FROZEN
    tok = free.data.tokenizer("zs")
    idf, weight = gen.lexical_weights(tok)
    original = {}
    with (d.h.DATA / "train_tokenized.jsonl").open("rb") as f:
        for line in f:
            z = orjson.loads(line)
            if z["is_tie"]:
                original[z["idx"]] = (z["c_ids"], z["r_ids"])
    out = dict(original_idf=idf, original_w=weight)
    sizes = {}
    for domain in d.DOMAINS:
        rows = [z for z in d.read(domain) if z["tie"]]
        sizes[domain] = len(rows)
        docs = [a for row in rows for a in original[row["id"]]]
        base, positive, _ = lex.fit(docs, len(tok))
        rules = [0] if domain == "natural" else list(range(1, 8))
        keys = np.array([[d.direction(row, domain, k) for k in rules] for row in rows])
        directions = signed(docs, base, keys)
        if domain == "natural":
            np.testing.assert_allclose(positive, directions[0], rtol=0, atol=1e-14)
        else:
            expected = np.array(d.CUTS[:7])
            for k in rules:
                for j, row in enumerate(rows):
                    a, b = row["sources"]
                    index = d.G.index(a) if a in d.G else d.G.index(b)
                    assert keys[j, k - 1] == expected[k - 1, index] * (1 if a in d.G else -1)
        out[domain + "_idf"] = base
        out[domain + "_w"] = directions
    rec = dict(
        code_digest=sha256_file(__file__),
        input=free.FROZEN,
        text=gen.LOCKED,
        signed=lex.signature(out),
        sizes=sizes,
        keys=d.CUTS[:7],
    )
    if LOCK.exists():
        assert load_json(LOCK) == rec
    np.savez_compressed(PATH, **out)
    if not LOCK.exists():
        print("directions", save_json(LOCK, rec))


def read():
    rec = load_json(LOCK)
    assert (
        rec["code_digest"] == sha256_file(__file__)
        and rec["input"] == free.FROZEN
        and rec["text"] == gen.LOCKED
    )
    z = dict(np.load(PATH, allow_pickle=False))
    assert lex.signature(z) == rec["signed"]
    return z


if __name__ == "__main__":
    build()
