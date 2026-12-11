# Unsigned thesis

**Backtesting Dependence in VaR: Simulation and Empirical Evidence from Financial Time Series Data**  
Juntao Mei, Department of Statistics, University of Chicago, 2025. Advisor: Wei Biao Wu.

[Read the compiled PDF](thesis_unsigned.pdf).

Compiled from the author's supplied `master_thesis.zip`. The original approval/title page was omitted in full, so this 22-page edition begins at the abstract. No signatures or administrative exam forms are included.

The LaTeX body from `\pagestyle{plain}` onward is exactly unchanged from the uploaded source. Tables, numbers, prose and conclusions have not been edited. Both figure PNGs, `ref.bib` and `table.tex` are byte-for-byte copies from the ZIP. `graphicx` was explicitly added to the preamble because the source uses `\includegraphics`. `table.tex` is retained as a supplied supporting file; the main document embeds its tables directly.

The maintained Python code includes later corrections. **The historical results in this PDF were not regenerated or revalidated using that code.** See [corrections](../docs/CHANGES.md) and [limitations](../docs/REPRODUCIBILITY.md).

## Build

Use a matching MiKTeX/TeX Live installation of biblatex and Biber:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape thesis_unsigned.tex
biber thesis_unsigned
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape thesis_unsigned.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape thesis_unsigned.tex
```

Validated with MiKTeX pdfTeX 1.40.29 and Biber 2.22. All 22 pages were rendered and inspected. Citations and contents resolve; the original dense tables produce overfull-box/float-size warnings, but their contents are visible. No table values or source-body layout commands were changed to suppress those warnings.
