"""Validate the actual role messages before publishing an output."""

import re

HISTORY_FORMAT = 2
STRATEGY_FORMAT = 5
EDITORIAL = "Editorial direction"
QUESTION = "Why this question matters"
TAKEAWAY = "What readers should remember"

ACL = [
    "Contribution type",
    "Paper summary",
    "Summary of strengths",
    "Summary of weaknesses",
    "Comments, suggestions, and questions",
    "Limitations",
    "Ratings",
    "Overall assessment",
    "Confidence",
    "Ethical concerns",
]
HISTORY = [
    "ACL assessment",
    "Significance and similarity",
    "Evolution across drafts",
    "Gains and losses",
    EDITORIAL,
    "Oral-level paper",
    "Experimental program",
    "Writing changes and uncertainty",
]
LEGACY_PLAN = [
    "Submission decision",
    "Four reports",
    "Program and priorities",
    "Experiments",
    "Writer brief",
]
STRATEGY = {
    "plan.md": [
        QUESTION,
        TAKEAWAY,
        "Submission decision",
        "Four reports",
        "Literature check",
        "Candidate papers",
        EDITORIAL,
        "Program and priorities",
        "Experiments",
        "Writer brief",
        "Evidence guide",
    ],
    "handoff.md": ["Scope and prerequisites", "Ordered protocol", "Records"],
    "gate.md": ["Strategy summary", "Execution boundaries"],
    "ledger_entry.md": ["Round record"],
}
IDENTITY = re.compile(
    r"(?i)(?:claude|anthropic|openai|chatgpt|\bgpt|codex|\bastra\b|\bopus\b|"
    r"\bsonnet\b|\bantigravity\b|\bgemini\b)(?:[-_. ]?\d+(?:[.-]\d+)*)?"
)
PRIVATE_LABEL = re.compile(r"(?im)\b(?:ACL|History)-[12]\b|^\s*MODE:\s*")
REFUSAL = re.compile(
    r"(?im)^\s*(?:error:|i (?:am unable to|can[’']?t|cannot) (?:access|read|review|comply|provide)|"
    r"i[’']m (?:sorry|unable to)|request failed|you[’']ve hit your limit)"
)


def sections(text, headings):
    if REFUSAL.search(text):
        raise ValueError("refusal or error message")
    parts = re.split(r"(?m)^## (.+?)\s*$", text.strip())
    if parts[1::2] != headings:
        raise ValueError(f"expected headings {headings}, got {parts[1::2][:12]}")
    bodies = dict(zip(parts[1::2], parts[2::2], strict=True))
    for title, body in bodies.items():
        if not body.strip():
            raise ValueError(f"empty section {title}")
    if len(text.split()) < 40:
        raise ValueError("insubstantial response")
    return bodies


def early_drafts(history):
    """Reserve attention for the first half of the configured order, rounded up."""
    return [path.rsplit("/", 1)[-1] for path in history[: (len(history) + 1) // 2]]


def require_early_source(body, history):
    cited = re.findall(r"(?<![\w-])draft-\d+\.pdf\b", body)
    if not set(cited).intersection(early_drafts(history)):
        raise ValueError("cite an early PDF filename in Editorial direction")


def valid_arr_score(raw):
    value = float(raw)
    return 1.0 <= value <= 5.0 and round(value * 2) == value * 2


def review(text, role, history=(), *, version=HISTORY_FORMAT):
    headings = ACL if role == "acl_reviewer" else HISTORY
    if version == 1:
        headings = [h for h in headings if h != EDITORIAL]
    bodies = sections(text, headings)
    if role == "history_reviewer":
        plain = text.replace("**", "").replace("`", "")
        if not history or not re.search(r"(?m)^HISTORY COVERAGE: COMPLETE\s*$", plain):
            raise ValueError("incomplete history coverage")
        table = bodies["Evolution across drafts"]
        for path in history:
            name = path.rsplit("/", 1)[-1]
            if name not in table:
                raise ValueError(f"missing historical comparison for {name}")
        if version >= 2:
            require_early_source(bodies[EDITORIAL], history)
    if role == "acl_reviewer":
        plain = text.replace("**", "").replace("`", "")
        for field in ("SOUNDNESS", "EXCITEMENT", "OVERALL"):
            ratings = re.findall(rf"(?m)^{field}:\s*(\d+(?:\.\d+)?)\s*$", plain)
            if len(ratings) != 1 or not valid_arr_score(ratings[0]):
                raise ValueError(f"missing or invalid {field}")
        confidence = re.findall(r"(?m)^CONFIDENCE:\s*(\d+)\s*$", plain)
        if len(confidence) != 1 or not 1 <= int(confidence[0]) <= 5:
            raise ValueError("missing or invalid CONFIDENCE")
        if not re.search(r"(?im)^ETHICS REVIEW: *(YES|NO)\s*$", plain):
            raise ValueError("missing ethics decision")


def strategy_mode(handoff):
    """Only one explicit decision at the start of the handoff can route a run."""
    lines = [line.strip() for line in handoff.splitlines() if line.strip()]
    modes = [line for line in lines if line.startswith("MODE:")]
    if len(modes) != 1 or len(lines) < 2 or lines[1] != modes[0]:
        raise ValueError("expected one strategy mode under Scope and prerequisites")
    if modes[0] not in {"MODE: REWRITE_ONLY", "MODE: EXPERIMENTS"}:
        raise ValueError("invalid strategy mode")
    return modes[0].split()[1]


def shared_opening(plan):
    """Reuse the strategist's exact argument. Archived plans have no shared paragraph."""
    match = re.search(rf"(?ms)^## {TAKEAWAY}[ \t]*\n(.*?)^## ", plan)
    if not match:
        return ""
    paragraph = match[1].strip()
    if not paragraph or re.search(r"\n\s*\n", paragraph):
        raise ValueError(f"expected one paragraph in {TAKEAWAY}")
    return paragraph + "\n\n"


def writing_packet(plan):
    """Separate the editorial assignment from its source notes. Old plans have only a brief."""
    parts = re.split(r"(?m)^## Writer brief\s*$", plan)
    if len(parts) != 2 or not parts[1].strip():
        raise ValueError("missing writer brief")
    pieces = re.split(r"(?m)^## Evidence guide\s*$", parts[1])
    if len(pieces) > 2 or not all(piece.strip() for piece in pieces):
        raise ValueError("invalid writer brief or evidence guide")
    files = {"writer_brief.md": shared_opening(plan) + pieces[0].strip() + "\n"}
    if len(pieces) == 2:
        files["evidence_guide.md"] = pieces[1].strip() + "\n"
    return files


def writer_brief(plan):
    return writing_packet(plan)["writer_brief.md"]


def split_strategy(text, *, version=STRATEGY_FORMAT, history=None):
    files = {}
    rest = text.strip()
    for name, headings in STRATEGY.items():
        first, _, rest = rest.partition("\n")
        if first.strip() != f"BEGIN {name}":
            raise ValueError(f"expected BEGIN {name}")
        body, end, rest = rest.partition(f"\nEND {name}")
        if not end or (rest and not rest.startswith("\n")):
            raise ValueError(f"missing END {name}")
        if re.search(r"(?m)^(BEGIN|END) ", body):
            raise ValueError("unexpected nested file")
        if name == "plan.md":
            if version == 1:
                headings = LEGACY_PLAN
            elif version < 5:
                headings = [h for h in headings if h != TAKEAWAY]
                if version < 4:
                    headings.remove(QUESTION)
                if version == 2:
                    headings.remove(EDITORIAL)
        bodies = sections(body, headings)
        if name == "plan.md" and version >= 3 and history is not None:
            require_early_source(bodies[EDITORIAL], history)
        files[name] = body.strip() + "\n"
        rest = rest.strip()
    if rest:
        raise ValueError("extra strategy output")
    if version >= 5:
        opening = shared_opening(files["plan.md"])
        files["gate.md"] = f"## {TAKEAWAY}\n{opening}" + files["gate.md"]
    return files
