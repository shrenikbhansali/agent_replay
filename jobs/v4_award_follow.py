"""Conditional mixed-domain jobs. No official test material enters the queue."""


def tasks(node, work, out):
    home = out / "mixed"
    base = "python3 -m v4.award_transfer"
    yield node(
        "extra-r1", work / "taco.json", 95, "python3 -m v4.award_extra", device="cpu"
    )
    for k in ("phi14", "gemma412"):
        yield node(
            "alt-" + k,
            home / f"smoke-{k}.json",
            18,
            f"python3 -m v4.award_shift_check {k}",
        )
    for k in ("o37", "qwen3"):
        yield node(
            "diag-" + k,
            out / f"controls/diagnosis-{k}.json",
            15,
            f"python3 -m v4.award_comprehension {k}",
        )
    yield dict(
        node(
            "decide",
            home / "decision.json",
            12,
            base + " decide",
            ["scr-report"],
            "cpu",
        ),
        external=["results/v4/split-credit/result-joint.json"],
    )
    lab = "runs/v4/award/mixed/"
    checks = [[".bench/oral/award/taco.json", "release"]]
    for part, b in [("train", 0), ("screen", 0)] + [("train", i) for i in range(1, 6)]:
        deps = ["extra-r1", "smoke-qwen3", "smoke-o37"]
        gates = checks.copy()
        if b:
            deps += ["decide", "mix-grade-train-0", "mix-grade-screen-0"]
            gates += [
                [lab + f + ".json", "release"]
                for f in ("decision", "train-0", "screen-0")
            ]
        final = []
        for j in range(4):
            for k in (
                ("gr8", "ms24") if part == "train" else ("gr8", "phi14", "gemma412")
            ):
                name = f"mix-{part}-{k}-{b}-{j}"
                parents = deps.copy()
                if k == "ms24":
                    parents.append(f"mix-train-gr8-{b}-{j}")
                if k in ("phi14", "gemma412"):
                    parents.append("alt-" + k)
                if k != "gr8" or part == "screen":
                    final.append(name)
                yield dict(
                    node(
                        name,
                        home / f"{part}-{k}-{b}-{j}.json",
                        {"gr8": 53, "ms24": 45, "phi14": 60, "gemma412": 95}[k],
                        f"{base} {part} {k} {b} {j}",
                        parents,
                        "h100" if k == "gr8" else "h200",
                    ),
                    checks=gates,
                )
        yield node(
            f"mix-grade-{part}-{b}",
            home / f"{part}-{b}.json",
            95,
            f"{base} grade {part} {b}",
            final,
            "cpu",
        )
    from pathlib import Path

    if Path(__file__).with_name("v4_award_matrix.py").is_file():
        from v4_award_matrix import matrix

        yield from matrix(node, home)
