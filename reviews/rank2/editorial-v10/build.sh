#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
export PATH="$root/../research/.tex/.TinyTeX/bin/x86_64-linux:$PATH"
export SOURCE_DATE_EPOCH=1798786800 FORCE_SOURCE_DATE=1
out="$(mktemp -d)"
trap 'rm -rf -- "$out"' EXIT
pdflatex -no-shell-escape -file-line-error -halt-on-error -interaction=nonstopmode -output-directory="$out" preview.tex >"$out/compile.log" || { tail -24 "$out/compile.log"; exit 1; }
if grep -E 'Overfull|LaTeX Warning|^!' "$out/preview.log"; then exit 1; fi
pdfinfo "$out/preview.pdf" |grep Pages
test "$(pdfinfo "$out/preview.pdf" |awk '/Pages:/{print $2}')" = 2
cp "$out/preview.pdf" preview.pdf
