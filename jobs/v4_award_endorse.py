"""Bounded teacher screen on two archives and two unscreened-by-outcome judges."""


def tasks(node, work, out):
    home = out / "endorsement"
    base = "python3 -m v4.endorsement"
    for domain in ("gsm", "bird"):
        for model in ("ms24", "o332"):
            item = f"{model} {domain}"
            tag = f"endorse-{model}-{domain}"
            target = home / model / domain
            yield node(
                tag + "-prepare",
                target / "meta.json",
                20,
                f"{base} prepare {item}",
                device="cpu",
            )
            yield node(
                tag,
                target / "complete.json",
                49,
                f"{base} run {item}",
                [tag + "-prepare"],
                "h200",
            )
