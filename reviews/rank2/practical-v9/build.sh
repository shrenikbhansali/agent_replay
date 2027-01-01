#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
export PATH="$root/../research/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
export SOURCE_DATE_EPOCH=1798786800 FORCE_SOURCE_DATE=1
out="$(mktemp -d)"
pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory="$out" note.tex >"$out/compile.log" || { tail -20 "$out/compile.log"; exit 1; }
pdfinfo "$out/note.pdf" | grep Pages
if grep -E 'Overfull|LaTeX Warning|^!' "$out/note.log"; then exit 1; fi
test "$(pdfinfo "$out/note.pdf" |awk '/Pages:/{print $2}')" = 2
cp "$out/note.pdf" note.pdf
echo "$out"
