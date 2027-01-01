"""Verify both prefilter logs and write nontextual identifiers, orders and grades."""

import json, csv, math
from common import D, R, read, get, sha, draw, grade
from student import view
from pilot_analysis import supported


def serialize(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(x):
    return sha(serialize(x).encode())


def run():
    files = {}
    for w, job in [("A", "8175118"), ("B", "8175119")]:
        path = D / f"collect_{w}_{job}.gz"
        pr = path.with_suffix(".prefilter.gz")
        files[w] = dict(raw=sha(path.read_bytes()), prior=sha(pr.read_bytes()))
        a, b = read(pr), read(path)
        with (R / f"{w}_collection.csv").open("w") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(
                "id group source selected_order propensity answer_in_first prompt_sha256 teacher_output_sha256 target_digest retained training_index".split()
            )
            k = 0
            rows = get(w, "train")[: 1024 if w == "A" else 2048]
            for r, y0, y in zip(rows, a["logs"], b["logs"], strict=True):
                assert (
                    y["data"] == r
                    and all(y[j] == v for j, v in y0.items())
                    and "keep" not in y0
                )
                assert y["order"] == draw(w, r, "native")
                assert y["propensity"] == 1 / (
                    2 if w == "B" else math.factorial(len(r["c"]))
                )
                t = y["target"]
                if w == "A":
                    assert t == y["order"][y["output"]["y"]] and y["keep"] == (
                        t in r["pass_ids"]
                    )
                    answer = int(y["order"][0] in r["pass_ids"])
                else:
                    assert t == y["output"]["y"] and y["keep"] == grade(r, t)
                    answer = supported(r, y["order"][0])
                out.writerow(
                    [
                        r["id"],
                        r["group"],
                        serialize(r.get("row", r.get("source"))),
                        serialize(y["order"]),
                        y["propensity"],
                        answer,
                        digest(y["prompt"]),
                        digest(y["output"]),
                        digest(t),
                        int(y["keep"]),
                        k if y["keep"] and k < (256 if w == "A" else 512) else "",
                    ]
                )
                k += int(y["keep"])
            files[w]["retained"] = k
    (R / "collection_hashes.json").write_text(json.dumps(files, indent=2) + "\n")
    print(files)
    assert files["A"]["retained"] == 544 and files["B"]["retained"] == 605


def A_grades():
    with (R / "A_pilot_grades.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "id arm seed mode picked_index pass eligible_count total_solutions".split()
        )
        for job, meta in json.loads((R / "A_development.json").read_text())[
            "jobs"
        ].items():
            (path,) = D.glob("pilot_A_*_" + job + ".gz")
            x = read(path)
            for mode in ("native", "early", "late"):
                for r, y in zip(
                    get("A", "pilot")[:256], x["result"]["pilot_" + mode], strict=True
                ):
                    assert r["id"] == y["id"] and view("A", r, mode) == y["order"]
                    t = y["order"][y["output"]["y"]]
                    assert (t in r["pass_ids"]) == y["passed"]
                    out.writerow(
                        [
                            r["id"],
                            meta["arm"],
                            meta["seed"],
                            mode,
                            t,
                            int(y["passed"]),
                            len(r["pass_ids"]),
                            len(r["c"]),
                        ]
                    )


if __name__ == "__main__":
    run()
    if (R / "A_development.json").exists():
        A_grades()
