# Is a spotlight-level Paper 1 within reach?

**Decision requested.** Should we keep Draft D, make a stronger argument from existing results, or risk another experiment? Give an independent scientific recommendation. D remains the frozen, unsubmitted candidate. This is one evolving paper. Treat old prompts, job requests and reviews as historical evidence. The task is research strategy only.

## Read selectively

1. Read `01_EVIDENCE_MAP.md` and the first page of D (63). Write down the strongest finding, its most economical competing explanation and a prediction that separates them **before** reading the prior advice.
2. Read D's two blind critiques at the ranges in the map. Follow two promising leads into the relevant sections, including the closest negative result. Check the final decision on retrieval before proposing another audit. Consult other drafts by page when a difference matters.
3. Stop gathering context when you can defend the decision. Aim for about 8,000 tokens of source excerpts on the first pass. The library includes 2,187 pages. Never dump a whole directory, archive, evidence manifest or ledger into chat.

## Return a decision memo

- Rank three materially different bets. Include the best case using existing evidence and at least one idea outside the previous plans. Explain the consequence for another researcher and the reason each bet could fail. Compare to the closest prior method and check primary sources if available.
- For the strongest bet, write a falsifiable one-sentence claim, sketch the defining figure and specify the smallest experiment that could rule it out. Include the obvious baseline, matched control, units, sample size rationale, effect worth acting on and a stop rule. Identify what survives a null.
- Give a 24-hour feasibility check and a 72-hour plan conditional on it passing. Separate estimates from measured costs. Assume access to ICE H100/H200s, with uncertain availability. Favor Qwen and an independent family on established datasets. Separate reused development data from genuinely fresh confirmation.
- Cite exact draft IDs and pages, review paths or experiment records. Distinguish evidence, inference and untested ideas. Explain what would change your recommendation. A defensible stop is welcome.

## Access

Use Python's standard library with the uploaded ZIP as `path`. Only print the excerpts you need.

```python
import io, zipfile
outer = zipfile.ZipFile(path)
library = zipfile.ZipFile(io.BytesIO(outer.read("Reading.zip")))
def take(name, start=1, count=15, limit=4000):
    lines = library.read(name).decode("utf-8-sig").splitlines()
    return "\n".join(lines[start-1:start-1+count])[:limit]
print(take("pages/63/001.txt", count=300, limit=6500))
```

After extracting the outer ZIP, an optional local shortcut is `python lookup.py read results 58 17`. Also try `page 63 1`, `sections results`, `read claude 57 24` or `find "magnitude equivalence"`. No archived scripts are required. If tools cannot read nested files, use the map for a provisional answer and state which records remain unchecked.
