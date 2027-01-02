# Independent reviews of the leading manuscripts

[Paper 1 revision history through E+ and the forecast experiments](../../PAPER_1_REVISION_HISTORY.md)

**[Which direction is worth pursuing?](ceiling/README.md)** [Claude](ceiling/claude.md) and [Codex](ceiling/codex.md) considered both manuscripts after all 440 fits finished. [Read the results and failed tests](../../results/v4/signed_advice/RESULTS.md). [D remains pinned](../../paper/safe-submission/README.md).

**[What survives verification?](next/README.md)** In the preceding round [Claude](next/claude.md) and [Codex](next/codex.md) recommended testing whether correct demonstrations carry the direction of a teacher’s reliance on advice. [Original launch record](../../results/v4/signed_advice/README.md).

**[Blind and historical reviews of the verified-demonstrations paper](correct/README.md)** · [Codex](correct/blind-codex.md) and [Claude](correct/blind-claude.md) scored draft E 4 and 3 blind. The historical comparison split between E and D. The [submission choice](../../paper/safe-submission/README.md) stays D. See also the [archive of 34 earlier versions](correct/ARCHIVE.md) and [post-review grade checks](correct/CHECKS.md).

**[What do models learn from correct answers?](conditional/README.md)** The new strategy compares two mechanisms, checks the archived gradient measurements, and specifies the prediction and the realistic consequence a successor paper needs.

**[Which draft received the oral recommendations?](inheritance/README.md)** Both advisers called the saved expanded training draft D a clear oral in the earlier strategy round. The new direction reviews address the teacher transfer experiments. The blind ratings remain unchanged.

**[What would earn an Outstanding Paper nomination?](branches/outstanding/README.md)** · [Claude](branches/outstanding/claude.md) · [Codex](branches/outstanding/codex.md). Both want a causal explanation and a practical advantage over simple repairs on full workloads. Includes a staged experiment plan, alternative hypotheses and sample-size checks.

**[When does a later token matter?](branches/README.md)** · [Claude](branches/claude.md) · [Codex](branches/codex.md) · [Fixed-token diagnostic](../../results/v4/late-choices/README.md) · [Training pilot](../../results/v4/split-credit/README.md). Both advise revising the claim. The pilot tests which decisions account for the earlier display effect.

**[Can a verified collection teach mistakes that aggregate counts miss?](hidden/README.md)** · [Claude](hidden/claude.md) · [Codex](hidden/codex.md) · [Frozen prediction test](../../prereg/v4_pairing_probe.md). Both reviewers favor keeping the one-token submission and testing the broader hypothesis separately.

**[Oral potential of the formal campaign](campaign/README.md)** · [Initial Claude memo](campaign/claude.md) · [Initial Codex memo](campaign/codex.md) · [Reviewed design](../../PAPER_V4_CAMPAIGN.md)

**[Independent feasibility reviews of the 30-fit pilot](shortcut/README.md)** · [Claude](shortcut/claude.md) · [Codex](shortcut/codex.md) · [Precision and recovery checks](shortcut/CHECKS.md). Both see conditional Outstanding potential and require stronger evidence before confirmation.

**[Can a training shortcut weaken later recognition of correct solutions?](collection/ceiling/README.md)** · [Claude on v2.1](collection/ceiling/claude.md) · [Claude on the proposed pivot](collection/ceiling/discussion/claude.md) · [Our recommendation](../../PAPER_V4_SHORTCUT.md)

**[Independent review of the written experimental design](collection/README.md)** · [Claude](collection/claude.md) · [Codex](collection/codex.md) · [Revised protocol](../../PAPER_V4_COLLECTION.md). Both identified ways the proposed tests could succeed without improved discrimination. These reviews cover v1 and v2.

**[Earlier discussion of hypothetical findings and Outstanding Paper advocacy](outstanding/sufficiency/README.md)** · [Claude](outstanding/sufficiency/claude.md) · [Codex](outstanding/sufficiency/codex.md). Both answered yes under the stated success conditions. The comparison includes partial outcomes and the controls that could change their judgments.

**[Research decision and outstanding-paper plan](../../PAPER_V4_OUTSTANDING.md)** · [Two strategy memos and checks on the saved runs](outstanding/README.md). These follow the four-way ranking and leave the blind ratings unchanged.

**[Four-way comparison](comparison/README.md)** · [Claude](comparison/claude.md) · [Codex](comparison/codex.md). Both reviewers preferred the expanded training manuscript and placed the expanded ranking paper second.

**[Expanded papers, 29 December](extensions/README.md)** · [Training reviews](extensions/training/) · [Ranking reviews](extensions/ranking/) · [Blind review protocol](extensions/PROTOCOL.md)

[**Which scores belong to which papers?**](VERSIONS.md) This table identifies the exact drafts and separates fresh reviews from strategy discussions.

**28 December 2026.** These are simulated ACL reviews of the authors' own research manuscripts. They are private feedback to help choose revisions. Scores have no standing in an actual conference process. A reviewer saw one paper per fresh session with no other reviews, author names, target rating, internal logs, or code/data supplement. A subsequent discussion includes that reviewer's own review and an author reply. The [internal assessment](../v3/SUBMISSION_READINESS.md) predates these reviews.

| Manuscript as reviewed | Codex review | Reply | Codex discussion |
|---|---|---|---|
| [One Token of Training Credit Can Decide When a Model Copies the Wrong Program](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/branch/branch.pdf) | [Initial](branch/codex-initial.md) | [Evidence and questions](branch/codex-reply.md) | [Follow-up](branch/codex-followup.md) |
| [Every Ranking from the Same Answers](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/matching/matching.pdf) | [Initial](matching/codex-initial.md) | [Evidence and questions](matching/codex-reply.md) | [Follow-up](matching/codex-followup.md) |

[Research decisions after discussion](DECISIONS.md) lists which suggestions change the papers and which tests could still overturn an interpretation.

The links above show the corresponding preprints. The submitted packets used the anonymous line-numbered **review** builds from the same sources. The two papers have 29 and 21 pages respectively. The actual [request](REQUEST.md), [reviewer instructions](REVIEWER.md), [follow-up questions](FOLLOWUP.md) and [offline packet builder](packet.py) are recorded. The reviewer instructions use the [ARR review form](https://aclrollingreview.org/reviewform) as a guide. We replace each CLI's default task instructions for these calls. This is local to the invocation. The account configuration and higher-level platform safeguards are unaffected.

| Same anonymous manuscripts | Claude review | Reply | Claude discussion |
|---|---|---|---|
| Program writers | [Initial](branch/claude-initial.md) | [Evidence and questions](branch/claude-reply.md) | [Follow-up](branch/claude-followup.md) |
| Pair accuracy | [Initial](matching/claude-initial.md) | [Evidence and questions](matching/claude-reply.md) | [Follow-up](matching/claude-followup.md) |

Each of the four initial reviews was independent. Later answers refer to different versions or proposed changes. Comparing their scores as if the basis had stayed fixed would be misleading. Claude's follow-up message inputs had SHA-256 `d48c0cbb504a018ab908a1e7655ffae7c73e2e5bc1f4353931d957dba4cc87ea` for the writers and `d761c1493b3541112b1d92f0ad27c351c156a15fa451223994f7a689342ac435` for pair accuracy. As with Codex, each included its own initial review, our selected new evidence, the original paper and the follow-up request. Neither discussion is an independent review of the new manuscript.

The [additional question to Codex](branch/generalization-request.md) and [response](branch/codex-beyond.md) focus on whether an intervention can change a computation. We supplied only the question, the model's own discussion, the original paper and a repeat of the question, with the original eight images and replacement reviewer instructions. This fresh high-effort run used the same Codex model and no external tools. Text input SHA-256 `b1a35e60e4c632fe3e2206df149d413cb05083b336c52d3da61689bb4cb79380`.

## Procedure

- Each submission has a text extraction of every page in PDF content order and eight rendered pages. We keep the appendix text in full. The same manuscript files are used for both systems. Diagrams beyond page eight may convey details missing from the extracted text. An answer stating that no supplement was provided refers to the review packet.
- Codex CLI 0.177.4 used `gpt-6.3-astra` with extra-high reasoning, [`model_instructions_file`](https://developers.openai.com/codex/config-reference), isolated working directories, no repository, read-only sandbox, no web access and ephemeral sessions. No tool calls occurred in the initial reviews. The supplied prompt was checked with the CLI's prompt preview. Follow-ups use a fresh session with the original submission, preceding review, reply and follow-up request. They assess proposed revisions and unresolved objections rather than rerating an unseen future draft.
- Claude Code uses its documented [`--system-prompt` replacement](https://code.claude.com/docs/en/cli-reference), no tools or MCP servers, an isolated working directory and no persisted sessions. Claude Code 2.1.352 ran `claude-opus-5-5` at high effort in each of the four sessions. We checked the reported model in the initialization event and usage record. The task had no tools and no other paper or model review in view.

## Independent challenge to the proposed mechanism

A separate [technical prompt](matching/technical-request.md) and [reply](matching/codex-technical.md) ask whether a proposed extension of the ranking paper is worth including. This was a new isolated Codex session with the same reviewer instructions and model, high reasoning effort, no other reviews or private results, and no evaluation score requested. A previous attempt at extra-high effort did not return a review. The text sent was the exact concatenation of the request and `prereg/v4_{one_bit_law,scalar_feedback,one_bit_boundaries,guarded_refresh}.md` in that order, SHA-256 `222c65bd4451053bb1511a73aa73050221136df5061bf2bef56ebe4b3b63115b`. The response evaluates a research note. It does not evaluate the revised manuscript or validate empirical results.

## Portable packets

[Download both frozen manuscripts and prompts](submissions.zip) or inspect the [manual one-review command](REPLAY.md). These files are independent of the changing drafts in `paper/`. The bundle contains no earlier reviews. We verified the eight original image bytes for each paper and reproduced both full Codex discussion messages byte for byte. The default invocation is an offline check. The review step uses a separately authenticated CLI and an explicit submission flag.

## Recreate a frozen packet offline

Build from a worktree at `e376c19` with the dependencies listed in its paper README. Use the path to this folder in the later worktree as `review_tools`. The required programs include Poppler and the ACL style and LaTeX dependencies of the original paper. A different TeX or Poppler build can affect byte equality. The hashes in `packet.py` distinguish that from the recorded build. The packet builder writes only locally.

```bash
for paper in branch matching; do
    (cd "paper/$paper" && bash make.sh review)
    python3 "$review_tools/packet.py" render "paper/$paper/build/review/$paper.pdf" \
      "$output/$paper" --original "$paper"
done
```

Reviews are working documents. Verify arithmetic, novel ideas and cited sources against the research record before adopting changes. Never represent a draft comment as an external evaluation. Track manuscript choices separately in the [campaign plan](../../PAPER_V4_PLAN.md) and [experiment log](../../CAMPAIGN_V4.md).

### A second technical discussion

The [new request](matching/winner-request.md) gave a fresh Codex reviewer the proposed sharp probability result, arithmetic, checker, legality code and deterministic quota decoder. The reviewer saw none of the earlier reviews. It used the same role and model as above with high reasoning effort. It did not have the released scores, compressed tables, reader or a tool for running code. Its [response](matching/codex-winner.md) concerns that note only. The scores it supplied despite the request for a discussion are not ratings of a finished revision.

This exchange changed the proposed lead of the evaluation paper. We checked the reviewer's equality observation, reverified the construction using the independent enumeration and added [limits on dependence within a prompt](../../prereg/v4_prompt_bounds.md). The [anonymous certificate bundle](../../paper/matching/winners.zip) now includes all of these checks, with [a short guide](../../demo/matching/WINNER.md).

## Review of the one-coin argument

[Follow-up request](matching/coin-request.md) · [Codex response](matching/codex-coin.md) · [Independent probability function](../../demo/matching/second_probability.py) · [Direct public-file run](../../results/v4/matching/coin/public.json). This isolated Codex session used the same replacement instructions and model at high effort. No overall manuscript rating was requested. It received the request, the text of [the original note](matching/winner-request.md), and the [previous assessment](matching/codex-winner.md) only. The combined message has SHA-256 `c14fd99f5a7ffb52013289ed6679e29dad697daf8968cccc85bc5d8d14730839`. The reviewer supplied a separate algorithm without seeing the probability code. It did not run anything. We inspected the code, used it verbatim in a new public-data calculation, and compared results on ICE. This is a second implementation and an author-run check, with no independent human replication.

## Review of the limiting argument

[Question](matching/limit-request.md) · [Codex response](matching/codex-limit.md) · [Proposed argument](../../prereg/v4_probability_principle.md). The reviewer received the question and the argument with links to local notes removed, SHA-256 `663704a3e111243fc5d022de17324fa154a843de5b2708f8c211fa937162c97b`. We used the same replacement instructions and model at high effort, in a fresh session with no tools. It assessed the mathematics before seeing any multiple-choice results. The general limit survived this check. The discussion supplies examples that explain exactly why positive initial margins and independent within-grade draws matter for a separate, more restrictive result. We will test that distinction empirically. This was a technical discussion, with no manuscript rescore.

## Fresh review of the rewritten rankings paper

[Assessment](matching/codex-revision.md) · [Prompt](ARTIFACT_REQUEST.md) · [Hashes](matching/revision-manifest.json) · [Packet builder](revision.py) · [Draft](../../paper/matching/matching.pdf). This fresh high-effort Codex session used the same replacement instructions and no access to past rounds, logs or scores. At commit `64b6a740` the input included the anonymous 42-page paper, images of the beginning, the complete Python sources in the four archives and selected data descriptions. It was a static review. The reviewer did not run code. This is a new assessment of a substantially different paper. We keep the original reviews and do not treat ratings from one model as independent human judgments. The [response plan](../../prereg/v4_prompt_product.md) separates results that were already available from new follow-ups.

## Discussion of the complete question distribution

[Questions and author response](matching/revision-reply.md) · [Full Codex answer](matching/codex-revision-followup.md) · [Decision log](DECISIONS.md). We gave the same anonymous replacement instructions, model and effort as the fresh review, the previous assessment in full, the first eight pages, the finite theorem, the proposed proof and its verification code and records. The critique and its reply concern the version at `64b6a740` and subsequent additions in the response. This is another isolated Codex run with the old review in context, without external tools or the ability to run the supplied code. Text input SHA-256 `54c7a862e338e537ea3038ffb77703e6c1e0d2cacd684c99dae7349be4c6ce82`. The two files labeled `product.json` in that packet refer to [certificate inputs](../../demo/matching/product.json) and [verified output](../../results/v4/matching/coin/product.json) respectively.

Its unsigned-input example is a real bug in the reusable helper as of `21be0f6d`. The data used for the original results were all signed. We [fixed the bug](../../demo/matching/score_columns.py) before running any multiple-choice analyses, added [deliberately invalid cases and exhaustive checks](../../demo/matching/test_cert.py) and repeated the full two GPQA calculations with no numerical changes. The [response decisions](DECISIONS.md) list other actions. The reviewer's support for oral advocacy is one model's simulated opinion. It is not evidence of actual reviewer or committee preferences.

## Regrading the same answers

The [transfer request](matching/transfer-request.md) and [reviewer's reply](matching/codex-transfer.md) examine the four changed comparisons, simultaneous constraints and a proposed robustness test. The anonymous input included the original manuscript excerpts, the previous mathematical response, sources and numerical records with their filenames. Its text digest was `f9e4227594e18302b5fb4156b34eed557c2e6eee1c7c94f78a32a35a094ee943`. Codex reviewed this statically with the same system instructions and high effort. This round requested no score. The reply contains a cancellation counterexample now covered by a regression test. The [next experiment](../../prereg/v4_keyed_replay.md) follows its specific request for a check of every reward against the actual encoded input and an independent rerun of the close decisions.

## Do the newer experiments still answer the most important earlier question?

[Claude Opus 5.5 High](branch/claude-history.md) · [Codex High](branch/codex-history.md) · [Manifest](branch/history-manifest.json) · [Packet builder](compare_drafts.py)

The [history reviewer](https://github.com/shrenikbhansali/agent_replay/blob/1c564479/autoresearch/prompts/reviewers/history_reviewer.md) from the main branch suggested a useful second kind of review. Two independent sessions compared the 31-page writer draft with the earlier solver upgrade, allocation and paired error manuscripts, totaling 98 pages. The packet had text from every page and images of the current first eight. Codex reports one unresolved image. Each reviewer saw the history in the same call, with the shared research and editorial instructions from that commit in the replacement system role. A retrospective assessment in this exercise is distinct from a fresh blind review. Neither reviewer saw the other answer, the experimental plans or the new results. We used the prompt files only. The previous project's driver, model routing and publishing steps were unnecessary.

## Independent choices of a paper after testing answer agreement

[Opus 5.5 High](matching/claude-strategy.md) · [Codex High](matching/codex-strategy.md) · [Manifest](matching/strategy-manifest.json) · [Packet](strategy.py) · [Decision](DECISIONS.md)

We adapted the research question, rival explanations and submission choices from the [strategist prompt](https://github.com/shrenikbhansali/agent_replay/blob/1c564479/autoresearch/prompts/strategist.md) on main. Both readers received the same 42-page ranking draft, first eight pages as images, the prompt-level proof, new protocols and an automatically extracted summary of all eight answer-order panels. They did not receive one another's evaluations. No reader had access to a network, the private response banks or the later tie-resolution study. This round asks which manuscript to **write**. It does not constitute an assessment of a paper containing the new tests. Some comments mistake incomplete examples for the final tally, an exclusion for a causal test, or the stronger 52-decision robustness result for the size of a measurement change. See the response in the decision log.

## Fresh reviews of the short paper on option order

[Opus 5.5 High](shuffle/claude-initial.md) · [Codex High](shuffle/codex-initial.md) · [Independent instructions](ACL_REVIEW.md) · [Evaluated draft](https://github.com/shrenikbhansali/agent_replay/blob/971e3299/paper/shuffle/shuffle.pdf)

The anonymous twenty-page paper, text and images of the opening at `971e3299` went to two fresh sessions with replacement instructions adapted from the ACL reviewer on main. No review history or artifact execution. The SHA-256 of the PDF is `d99188e82c7020ea2c29c2e9b1644f0ff4f3291525b3c2faff3b019725b04294` and that of the submitted text is `9f0fadf25772d49bfe50ff60b83a672a2b0b76cd87b05e7edfb50c961371be36`. The assessments differ on how much a deliberately constructed dependence matters in practice. We retain both.

## Can a training convention change a computation?

[Opus 5.5 High](branch/claude-calculation.md) · [Codex High](branch/codex-calculation.md) · [Manifest](branch/calculation-manifest.json) · [Packet](writer_strategy.py)

Two new sessions used the strategist and editorial guidance on main. Both saw the same original writer paper, the registered tests, the three-seed constructed results, single-seed academic results and partial gradient and public-data controls available at `2e4d0380`. Neither saw the other response, individual outputs, code or later seeds. This was a choice of direction, separate from reviewing a completed manuscript. The recommendations differ substantially. The distinction between verbalized and direct answers matters to both. See [decisions](DECISIONS.md).

## Direct comparison for the 42-page rewrite

[Opus 5.5 High](matching/claude-revision.md) · [Codex High](matching/codex-revision.md) · [Shared packet digests](matching/revision-manifest.json)

Claude received a clean copy of the original text, eight page images and system instructions after a digest check against the Codex manifest. No earlier reply, strategy memo or later demonstration was included. Claude found the sharp maximum credible but the practical interpretation unconvincing. It recommends checking selection among ordinary random seeds, the actual generation process, and the more permissive design that samples occurrences as well as partners. We will separate these from the deliberately coordinated extreme.
