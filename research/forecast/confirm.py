"""Run one locked arm. Requires the Git lock commit and verifies file contents."""

from common import *
from student import fit, schedule, view
from lock import tier
import sys, subprocess, time

H = Path("research/forecast")
lock = H / "protocols/B1.json"


def freeze(commit):
    z = json.loads(lock.read_bytes())
    assert (
        subprocess.check_output(["git", "show", commit + ":" + str(lock)])
        == lock.read_bytes()
    )
    assert kv(z["hashes"]) == z["hashes"]
    return z


def assignments(z, arm, seed, tr):
    for keep, redraw in zip(
        schedule("B", tr, "keep", seed, z["ntrain"]),
        schedule("B", tr, "redraw", seed, z["ntrain"]),
        strict=True,
    ):
        r, a, y, v = keep
        assert r == redraw[0] and y == v == redraw[2] == redraw[3]
        if arm == "remove":
            a = []
        if arm == "redraw" or (
            arm in ("audit", "gate") and not z[arm][tier(r, z["cuts"])][a[0]]
        ):
            a = redraw[1]
        assert grade(r, y)
        yield r, a, y, v


def run(arm, seed, commit):
    from v4.choice import load_reader
    import torch

    start = time.monotonic()
    z = freeze(commit)
    assert seed in z["seeds"] and arm in z["arms"]
    m = z["learner"]
    job = os.environ["SLURM_JOB_ID"]
    fn = D / f"B1_{arm}_{seed}_{job}"
    tr = read(D / "collect_B_8175119.gz")
    items = list(assignments(z, arm, seed, tr))
    ev = get("B", "reserve")[: z["n"]]
    assert len({r["id"] for r in ev}) == z["n"]
    assert not {r["group"] for r in ev} & {
        r["group"] for p in ("train", "pilot", "cal") for r in get("B", p)
    }
    model, tok = load_reader(m)
    for r, a, _, _ in items:
        assert encode(tok, m, "B", r, a) == encode(
            tok, m, "B", dict(r, invisible=key(r["id"]) % 2), a
        )
    model, receipt = fit(model, tok, m, "B", items, seed)
    write(str(fn) + ".training.gz", receipt)
    model.save_pretrained(str(fn) + "_adapter", save_embedding_layers=False)
    info = dict(
        arm=arm,
        seed=seed,
        job=job,
        lock=commit,
        initial=receipt["initial"],
        final=receipt["final"],
        fit_and_load_s=time.monotonic() - start,
        device=torch.cuda.get_device_name(),
        model=sources(m),
    )
    output = {}
    for mode in z["rank_order"]:
        pairs = [(r, encode(tok, m, "B", r, view("B", r, mode))) for r in ev]
        res = infer(model, tok, "B", pairs)
        output[mode] = [
            dict(
                id=r["id"],
                group=r["group"],
                output=x,
                passed=int(grade(r, x["y"])),
                prompt=prompt("B", r, view("B", r, mode)),
            )
            for r, x in zip(ev, res, strict=True)
        ]
        if mode == "native":
            check = infer(model, tok, "B", pairs[:16])
            info["changed_of16"] = sum(x["y"] != y["y"] for x, y in zip(check, res))
            output["repeat"] = check
        print(mode, len(res), "seconds", time.monotonic() - start)
    info.update(
        seconds=time.monotonic() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    write(str(fn) + ".gz", dict(info=info, result=output))
    (R / (fn.name + ".json")).write_text(
        json.dumps(info, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
