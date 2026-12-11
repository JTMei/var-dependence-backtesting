# Portfolio validation

Checked December 10, 2026. These checks validate packaging and limited execution, not the thesis conclusions.

| Check | Result |
| --- | --- |
| Four notebooks: notebook schema and Python cell syntax | Passed |
| Notebook source comparison | Passed; only the documented figure-output path differs |
| Helper module and example Python syntax | Passed |
| Saved power results | Passed: 44 entries, seven frequencies each, all in [0, 1] |
| Manifest destination SHA-256 values | Passed |
| Offline example using original helper module | Passed; all reported p-values finite and in [0, 1] |
| Full simulation and empirical reproduction | Not performed; known blockers documented |
| Clean installation of all notebook dependencies | Not tested |

The example ran on Python 3.12 with NumPy 1.26.3, pandas 2.1.4, SciPy 1.12.0 and arch 9.0.0. Notebook schema checks used nbformat 5.9.2. The arch dependency was installed in the preparation workspace; these are validation-environment versions, not recovered historical requirements.

Example p-values:

| Procedure | Independent synthetic sequence | Clustered synthetic sequence |
| --- | ---: | ---: |
| Markov | 0.440147 | 0 |
| Generalized Markov (s=5) | 0.821331 | 0 |
| Duration polynomial (h=2) | 0.967674 | 2.35299e-7 |
| Discrete runs | 0.132981 | 2.11824e-27 |
| Randomized runs | 0.121643 | 1.63888e-27 |

Displayed zero values can reflect numerical saturation in the original `1 - chi2.cdf` calculation. This single illustrative comparison is not an empirical size or power estimate.
