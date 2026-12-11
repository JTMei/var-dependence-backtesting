# Portfolio validation (updated December 10, 2026)

These checks validate the maintained code and document build, not the thesis conclusions. No thesis experiments were rerun and no historical results were replaced.

| Check | Result |
| --- | --- |
| Focused unit/regression suite | 19 tests passed; offline synthetic inputs and mocked experiment bookkeeping |
| Four notebooks in real Jupyter kernels | All cells passed with `RUN_EXPERIMENTS=False`; downloads, experiments and new plots skipped |
| Module and example execution | Passed; all eight forecast models exercised on one synthetic window |
| Saved power results | Passed: 44 entries, seven frequencies each, all in [0, 1] |
| Historical figures and result JSON | Hashes unchanged from initial portfolio |
| Offline example using maintained helper module | Passed; all reported p-values finite and in [0, 1] |
| Unsigned thesis | Compiled with pdfLaTeX/Biber; 22 pages rendered and inspected; no approval page |
| Thesis source body and supplied figure/bibliography assets | Exact preservation verified against uploaded ZIP |
| Full simulation and empirical reproduction | Deliberately not performed, at author's request |
| Clean installation of all notebook dependencies | Not tested |

Tests ran on Python 3.12 with NumPy 1.26.3, pandas 2.1.4, SciPy 1.12.0 and arch 9.0.0. Notebook checks used nbformat 5.9.2 and nbclient. These are validation-environment versions, not recovered historical requirements. No yfinance request was made. The unsigned PDF used MiKTeX pdfTeX 1.40.29 and Biber 2.22; citations resolve. Original dense-table layout warnings remain, with visible table contents and unchanged body source.

Example p-values:

| Procedure | Independent synthetic sequence | Clustered synthetic sequence |
| --- | ---: | ---: |
| Markov | 0.480916 | 1.79828e-27 |
| Generalized Markov (s=5) | 0.821331 | 1.63668e-19 |
| Duration polynomial (h=2) | 0.967674 | 2.35299e-7 |
| Discrete runs | 0.132981 | 2.11824e-27 |
| Randomized runs | 0.121643 | 1.63888e-27 |

The maintained implementation uses survival functions for small tail probabilities. This single illustrative comparison is not an empirical size or power estimate.

The regression suite covers exact small-sample runs probabilities, Markov likelihood counts, censored geometric survival days, deterministic randomization, synthetic GARCH execution, filtered-residual quantiles, strictly prior forecast samples, monthly date alignment, immutable plotted values, model labels, result-table dimensions, and failure accounting without redrawing simulations.
