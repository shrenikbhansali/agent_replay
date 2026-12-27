"""Development-only panels. BIRD 'test' is the ten reused TRAIN databases from v3."""

import itertools
from typing import NamedTuple

import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import NEW, ORAL, REPORT

SPECS = {
    "bird": ("e81_bird_sameslot", "test", "bank_ms24", "db_id", "ok", "exec_ok", "sql"),
    "lcb": (
        "e82_lcb_upgrade",
        "dev",
        "bank_phi14_o37_o332",
        "contest_id",
        "all_pass",
        "public_pass",
        "code",
    ),
    "tab": ("e91_tabmwp_v2", "dev", "bank_phi14_gr8", "cluster", "ok", None, "text"),
}


class Panel(NamedTuple):
    rows: list
    by_model: dict
    hashes: dict
    cluster: np.ndarray
    ok: dict
    signal: dict
    proposals: dict


def load_panel(task, split="dev", models=None):
    assert split in ("train", "dev")
    folder, part, base, cluster, grade, signal, text = SPECS[task]
    if split == "train":
        part = "train"
    bp = ORAL / folder / f"{base}_{part}.json"
    rows = load_json(bp)
    hashes = {bp.name: sha256_file(bp)}
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(rows)
    by_model, ok, available, proposals = {}, {}, {}, {}
    for work in [ORAL / folder, NEW / folder]:
        for path in sorted(work.glob(f"draft_*_{part}.json")):
            m = path.name[len("draft_") : -len(f"_{part}.json")]
            if models is not None and m not in models:
                continue
            if m in by_model:
                raise ValueError(f"Duplicate solver artifact {m}, {part}")
            digest = sha256_file(path)
            if task != "tab":
                manifest = load_json(path.with_name(path.stem + "_summary.json"))
                assert digest == manifest["draft_sha256"]
            hashes[path.name] = digest
            d = load_json(path)
            index = {x["id"]: x for x in d}
            assert len(d) == len(index) == len(ids) and set(ids) == set(index)
            aligned = [index[i] for i in ids]
            assert all(x[grade] in (0, 1) for x in aligned)
            by_model[m] = aligned
            ok[m] = np.array([int(x[grade]) for x in aligned])
            available[m] = np.array([int(x[signal]) if signal else 1 for x in aligned])
            proposals[m] = [x[text] for x in aligned]
            if task == "bird":
                assert all(x[cluster] == r[cluster] for x, r in zip(aligned, rows))
                if m in rows[0]["oks"]:
                    assert all(bool(r["oks"][m]) == bool(x[grade]) for x, r in zip(aligned, rows))
            if task == "tab":
                from exp1319_e91_tabmwp_v2 import num_matches

                assert all(num_matches(x[text], r["gold"]) == x["ok"] for x, r in zip(aligned, rows))
    if models is not None:
        assert set(by_model) == set(models), (models, by_model.keys())
    return Panel(
        rows, by_model, hashes, np.array([str(r[cluster]) for r in rows]), ok, available, proposals
    )


def crossfit(p, solvers):
    """Rank solvers only on the other clusters, then use first feasible, else top."""
    fallback = np.zeros(len(p.rows), dtype=int)
    standalone = fallback.copy()
    for c in np.unique(p.cluster):
        test = p.cluster == c
        rank = sorted(solvers, key=lambda s: (-p.ok[s][~test].mean(), s))
        standalone[test] = p.ok[rank[0]][test]
        fallback[test] = standalone[test]
        for s in reversed(rank):
            hits = test & (p.signal[s] == 1)
            fallback[hits] = p.ok[s][hits]
    return standalone, fallback


def summary(task):
    p = load_panel(task)
    solvers = sorted(p.ok)

    def summary_for(names):
        solo, fb = crossfit(p, names)
        oracle = np.max([p.ok[k] for k in names], axis=0)
        n_pass = np.sum([p.ok[k] for k in names], axis=0)
        return dict(
            n_pass_hist=np.bincount(n_pass, minlength=len(names) + 1).tolist(),
            distinct_ties=sum(
                len({p.proposals[k][i].strip() for k in names if p.ok[k][i]}) >= 2
                for i in range(len(p.rows))
            ),
            best_solo=int(max(p.ok[k].sum() for k in names)),
            crossfit_solo=int(solo.sum()),
            crossfit_fallback=int(fb.sum()),
            oracle=int(oracle.sum()),
            room_pp=round(float(100 * (oracle - fb).mean()), 3),
        )

    pairs = {}
    for a, b in itertools.combinations(solvers, 2):
        pairs[a + "-" + b] = {
            **summary_for([a, b]),
            "a_only": int(sum(p.ok[a] > p.ok[b])),
            "b_only": int(sum(p.ok[b] > p.ok[a])),
        }
    full = summary_for(solvers)
    print(
        task,
        len(p.rows),
        len(set(p.cluster)),
        {k: round(100 * v.mean(), 1) for k, v in p.ok.items()},
        full,
    )
    return dict(
        n=len(p.rows),
        clusters=len(set(p.cluster)),
        hashes=p.hashes,
        solo={k: int(v.sum()) for k, v in p.ok.items()},
        pairs=pairs,
        full=full,
    )


if __name__ == "__main__":
    save_json(REPORT / "development.json", {t: summary(t) for t in SPECS}, overwrite=True)
