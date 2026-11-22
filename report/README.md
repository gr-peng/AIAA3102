# Report

- [report.pdf](report.pdf) is the final report.
- [report.tex](report.tex) is the standalone LaTeX source.
- [figures/](figures/) contains its image assets.
- [report.md](report.md) is the editable Markdown source.
- [metadata.yaml](metadata.yaml) defines the title, abstract and package options.
- [neurips_2026.sty](neurips_2026.sty) is the style from the official NeurIPS 2026 author kit. The course title block uses the style's preprint mode with the conference footer suppressed.

[Official author kit](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)

From the repository root, build the LaTeX source using XeLaTeX from TeX Live with its standard LaTeX packages.

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

After editing the Markdown, regenerate the LaTeX from the same directory with Pandoc 3.

```bash
pandoc report.md --metadata-file=metadata.yaml --standalone --to=latex \
  --pdf-engine=xelatex -V colorlinks=true -o report.tex
```
