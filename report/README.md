# Report

- [report.pdf](report.pdf) is the final report.
- [report.tex](report.tex) is the standalone LaTeX source.
- [figures/](figures/) contains its image assets.
- [report.md](report.md) is the editable Markdown source.

From the repository root, build the LaTeX source using XeLaTeX from TeX Live with its standard LaTeX packages.

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

After editing the Markdown, regenerate the LaTeX from the same directory with Pandoc 3.

```bash
pandoc report.md --standalone --to=latex --pdf-engine=xelatex \
  -V geometry:margin=0.85in -V fontsize=11pt -V colorlinks=true -o report.tex
```
