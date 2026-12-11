# Research map

| Thesis section | Repository entry | Purpose |
| --- | --- | --- |
| 2: Procedures for Testing VaR | `code/test_functions.py` | Markov, generalized Markov, duration, runs and geometric-VaR functions |
| 3: Accuracy Test | `code/rep.ipynb` | Bernoulli-null rejection-frequency simulations |
| 4: Power Test | `code/rep.ipynb`, `code/ptest_results.json` | GARCH-based alternatives and archived simulation results |
| 5: Empirical Application | `code/empirical_Data3.ipynb` | Monthly evaluation workflow, S&P 500 and exploratory Nasdaq calculations |
| Earlier empirical work | `code/empirical_Data.ipynb`, `code/empirical_Data2.ipynb` | Earlier exploratory versions, retained for provenance |
| Thesis illustrations | `figures/` | Original PNG assets with original filenames |

This map is based on the contents, not an assertion that each artifact exactly regenerates a published thesis table. No final notebook designation was supplied. `empirical_Data3.ipynb` is the most extensive monthly workflow but has unresolved defects.

## Saved power-result schema

`code/ptest_results.json` maps strings of the form `"rho sample_size"` to seven rejection frequencies. The generating `power_test` function in `rep.ipynb` orders them as:

1. First-order Markov (`LRM_ind`).
2. Generalized Markov, lag 5.
3. Generalized Markov, lag 10.
4. Generalized Markov, lag 15.
5. Orthogonal-polynomial duration, order 2.
6. Discrete runs (`runs_p_value`).
7. Continuous randomized runs (`RVaR_p_value`, left-sided).

There are 44 parameter combinations: 11 rho values from 0.10 to 0.60 and sample sizes 250, 500, 750 and 1000. The generating notebook uses 5% VaR, a 5% test threshold and a default of 10,000 repetitions. Those settings are inferred from code; the JSON does not store seeds or environment metadata. It does **not** contain the geometric-VaR results. Use the function order above, not the inconsistent labels in the notebook's table-export cell.

## What changed during organization

- Preserved `test_functions.py`, `ptest_results.json` and all PNG figures byte-for-byte.
- Preserved notebook code and markdown, except the machine-specific figure directory in `empirical_Data3.ipynb`, changed to `../generated/figures`.
- Removed notebook outputs, execution counts, cell metadata and widget state. Original notebooks remain in the source thesis folder.
- Added README, dependency list, documentation, `.gitignore` and an offline example. These additions were prepared with AI assistance; they are not original thesis experiments.
- Omitted R code at the author's request; omitted signed PDF, exam forms, caches, Windows metadata, R history and the incomplete 25-byte `data.json`.

`source-manifest.json` records relative source locations, destination paths and SHA-256 hashes. The thesis source directory was not modified.
