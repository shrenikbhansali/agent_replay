"""Counterbalanced advice, with optional transfer from independently checked teachers."""

from itertools import product

READERS = ("qwen3", "o37")
TEACHERS = ("ms24", "o332")
SEEDS = tuple(range(270101, 270106))


def tasks(node, work, out):
    home = out / "suggestion"
    data = "python3 -m v4.suggestion_data"
    run = "python3 -m v4.suggestion_run"
    score = "python3 -m v4.suggestion_report"
    for model in TEACHERS:
        yield node(
            f"suggest-gate-{model}",
            home / f"gate-{model}.json",
            25,
            f"python3 -m v4.suggestion_gate {model}",
            [f"endorse-{model}-gsm"],
            "cpu",
        )
        yield node(
            f"suggest-sign-{model}",
            home / f"sign-{model}.json",
            15,
            f"python3 -m v4.advice_sign {model}",
            [f"suggest-gate-{model}"],
            "cpu",
        )
    for reader in READERS:
        pack = "suggest-pack-" + reader
        yield node(pack, home / f"{reader}.json", 25, f"{data} {reader}", device="cpu")
        for model in TEACHERS:
            yield dict(
                node(
                    f"suggest-draw-{reader}-{model}",
                    home / f"{reader}-{model}.json",
                    20,
                    f"{data} {reader} --teacher {model}",
                    [pack, f"suggest-gate-{model}"],
                    "cpu",
                ),
                gate=[str(home / f"gate-{model}.json"), "release"],
            )
        for source, arm, seed in (("base", "base", 0), ("tie", "follow", SEEDS[0])):
            name = f"{reader}-{source}-{arm}-{seed}"
            yield node(
                "suggest-" + name,
                home / "fits" / name / "complete.json",
                50,
                f"{run} {reader} {source} {arm} {seed}",
                [pack],
                "h200" if reader == "qwen3" else "h100",
            )
        yield node(
            "suggest-verify-" + reader,
            home / f"checked-{reader}.json",
            35,
            f"{score} {reader} check",
            [
                f"suggest-{reader}-base-base-0",
                f"suggest-{reader}-tie-follow-{SEEDS[0]}",
            ],
            "cpu",
        )
    panels = {}
    for seed, source in product(SEEDS, ("tie", *TEACHERS)):
        arms = (
            ("follow", "oppose", "mixed", "sharedfollow", "sharedoppose")
            if source == "tie"
            else ("keep", "redraw", "remove")
        )
        for arm, reader in product(arms, READERS):
            name = f"{reader}-{source}-{arm}-{seed}"
            tag = "suggest-" + name
            panels.setdefault((reader, source), []).append(tag)
            if (source, arm, seed) == ("tie", "follow", SEEDS[0]):
                continue
            parents = ["suggest-verify-" + reader]
            if source != "tie":
                parents.extend(
                    [f"suggest-draw-{reader}-{source}", f"suggest-sign-{source}"]
                )
            yield node(
                tag,
                home / "fits" / name / "complete.json",
                50,
                f"{run} {reader} {source} {arm} {seed}",
                parents,
                "h200" if reader == "qwen3" else "h100",
            )
    for (reader, source), parents in panels.items():
        yield node(
            f"suggest-report-{reader}-{source}",
            home / f"report-{reader}-{source}.json",
            45,
            f"{score} {reader} {source}",
            parents + ["suggest-verify-" + reader],
            "cpu",
        )
