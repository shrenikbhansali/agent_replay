#!/usr/bin/env bash
# Private build environment, no modification of login shell or shared TeX files.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p .tex
pkg=TinyTeX-linux-x86_64-v2026.12.04.tar.xz
if [[ ! -e .tex/"$pkg" ]]; then
    curl -fLsS --retry 3 --max-time 210 https://github.com/rstudio/tinytex-releases/releases/download/v2026.12.04/"$pkg" -o .tex/"$pkg".part
    mv .tex/"$pkg".part .tex/"$pkg"
fi
echo "4623bb08cc7f7e591005d057f926d88b037bc8693222eb577140122a5a6058ea  .tex/$pkg"|sha256sum -c -
if [[ ! -e .tex/.installed ]]; then
    tar xJf .tex/"$pkg" --no-same-owner --no-same-permissions -C .tex
    touch .tex/.installed
fi
find .tex -name "pdflatex" |head
sha256sum --check env/template.sha256
if [[ ! -e .tex/forloop.tar.xz ]]; then
    curl -fLsS --retry 3 --max-time 50 https://mirrors.ctan.org/systems/texlive/tlnet/archive/forloop.tar.xz -o .tex/forloop.tar.xz
fi
echo "68d66228d175638554493a011959d607c88d610c5d8e705600a68df310c91a5e  .tex/forloop.tar.xz"|sha256sum -c -
tar xJOf .tex/forloop.tar.xz tex/latex/forloop/forloop.sty > .tex/forloop.sty
unzip -j -n env/icml2027.zip 'icml2027/*.sty' 'icml2027/icml2027.bst' -d paper
