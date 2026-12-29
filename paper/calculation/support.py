"""Assemble a shorter submission appendix from the complete study record.

Select tables by name, never by measured values or fit count. Keep LaTeX
conditionals from the source for interim builds. The long form is available
with 'bash make.sh record'. Both editions use the same computed tables.
"""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FLOAT = re.compile(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", re.S)
KEY = re.compile(r"\\rows\{([^}]+)\}")


def extract(file, keep=None, start="", end="", changes=()):
    text = (HERE / (file + ".tex")).read_text()
    if start:
        assert text.count(start) == 1, start
        text = text[text.index(start) :]
    if end:
        assert text.count(end) == 1, end
        text = text[: text.index(end)]
    for src, dst in changes:
        assert text.count(src) == 1, src
        text = text.replace(src, dst)
    if keep is not None:
        requested = set(keep.split())
        seen = set()

        def select(match):
            ids = set(KEY.findall(match.group(0)))
            assert ids, match.group(0)
            if requested.intersection(ids):
                seen.update(ids)
                return match.group(0)
            return ""

        text = FLOAT.sub(select, text)
        assert requested <= seen, (file, requested - seen)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def submission():
    parts = [
        r"""\section*{Guide to the evidence}
\noindent
For the two generations, see Appendix~\ref{app:relay} for the single-response procedure and Appendix~\ref{app:chain} for the matched comparison. See Appendix~\ref{app:chooser} for the prompts, decisions and paired controls and Appendix~\ref{app:predict} for the frozen predictions. For token credit see Appendices~\ref{sec:credit} and~\ref{app:control}. For whole explanations and public solutions see Appendices~\ref{app:relabeled} and~\ref{app:public}.

\paragraph{How to check the results.}
The offline archives reproduce analyses of numerical grades. They contain no raw generations or model weights. Use the following files.
\begin{itemize}
\item \texttt{chooser.zip} covers the judge and order experiments.
\item \texttt{sequences.zip} covers new judges, free explanations and two generations of students.
\ifnum\relayN>0\relax
\item \texttt{relay.zip} uses a single reply at each teaching transition.
\fi
\ifnum\orderFits>0\relax
\item \texttt{order.zip} crosses the two letterings with the three display rules.
\fi
\ifnum\jointFits>0\relax
\item \texttt{joint.zip} audits balanced order logs and reproduces the comparisons with both letterings in one fit.
\fi
\item \texttt{selection.zip} covers the public lists.
\ifnum\trimFits>0\relax
\item \texttt{width.zip} compares full and reduced lists for the same problems.
\fi
\item \texttt{supplement.zip} covers the numerical writers and teaching controls.
\end{itemize}""",
        extract("protocol", start=r"\section{Design"),
        extract(
            "chooser",
            "chooserjudges advicegaps views singlegaps chooserassignment labelgaps labeleffects labelmeans pathletter pathlettercounts pathletterfits",
        ),
        extract(
            "sequences",
            "predictrows predicttests omitjudge orderviews orderprimary ordermae prosenew prosereference chainbank chainfront chainpass chainlimits chainlevels formatlevels formatpasses",
        ),
        r"\clearpage",
        extract("relay"),
        extract("joint"),
        extract("credit", end="Even matching token counts"),
        extract("problems", changes=[(r" (Appendix~\ref{app:swap})", "")]),
        extract("prefix"),
        extract(
            "appendix",
            "path_levels path_joint replay edits generated events_one one_details levels",
            changes=[
                (
                    r"\input{one_protocol}",
                    extract(
                        "one_protocol", end=r"\paragraph{Does the same error recur?}"
                    ),
                )
            ],
        ),
        extract(
            "auditnotes",
            end=r"\paragraph{Programming controls.}",
            changes=[
                (
                    r" For programs, \ctrlProg{} of twelve clear the corresponding accuracy tests.",
                    "",
                )
            ],
        ),
        extract("uncertainty", "ci_path ci_one prob_one diff_one"),
        extract("longapp", "rules", end=r"\section{Generating explanations}"),
        r"\clearpage",
        extract("verified"),
        extract(
            "cross", "crosssteps crossassign crossci crossfits crossone"
        ).removeprefix(r"\clearpage"),
        extract("rounds", "extrastudy extratests issuance once issuedelta issuecost"),
        r"\clearpage",
        extract("verbal"),
        extract(
            "longapp",
            "reasoning draft",
            start=r"\section{Generating explanations}",
            end=r"\subsection{The numerical calculation in replies that pass}",
        ),
        extract(
            "longapp",
            "teachers students",
            start=r"\section{Can a second model learn",
            end=r"\clearpage",
        ),
        r"\clearpage",
        extract("ordinary"),
        extract(
            "collectors",
            "trace dose certainty extra",
            end=r"\subsection{When neither proposal",
        ),
        extract(
            "public", "liststats listcontrasts listsize trimcomparisons trimlevels"
        ),
    ]
    # Allow double-column tables to share a page with the next subsection.
    return ("\n\n".join(parts).replace(r"\clearpage", "") + "\n").encode()
