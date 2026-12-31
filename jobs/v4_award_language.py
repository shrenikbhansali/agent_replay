"""Diagnostic wording study, independently of stopped or released student chains."""


def tasks(node, work, out):
    home = out / "advice_language"
    for model, minutes in (("ms24", 55), ("q314", 42), ("o332", 65), ("phi14", 42)):
        tag = f"language-{model}"
        folder = home / model
        yield node(
            tag + "-pack",
            folder / "meta.json",
            20,
            f"python3 -m v4.advice_language prepare {model}",
            device="cpu",
        )
        yield node(
            tag,
            folder / "complete.json",
            minutes,
            f"python3 -m v4.advice_language run {model}",
            [tag + "-pack"],
            "h200" if model in ("ms24", "o332") else "h100",
        )
        yield node(
            tag + "-report",
            folder / "report.json",
            30,
            f"python3 -m v4.advice_language_report {model}",
            [tag],
            "cpu",
        )
