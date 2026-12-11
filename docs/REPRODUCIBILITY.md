# Reproducibility and interpretation

The current Python modules correct the issues found during organization. See [CHANGES.md](CHANGES.md) for each implementation decision and [VALIDATION.md](VALIDATION.md) for the checks performed.

## What was verified

The reusable functions pass focused offline unit/regression tests. All four notebooks execute in a real Jupyter kernel with `RUN_EXPERIMENTS=False`. The unsigned PDF compiles from the supplied LaTeX with resolved references, and its 22 pages were visually inspected.

## What was deliberately not run

At the author's request, the thesis Monte Carlo grids, empirical market-data analysis and figure generation were not rerun. No prices were downloaded. The original `ptest_results.json`, historical figure PNGs and numerical tables in the thesis remain untouched. A passing unit test does not certify those historical results.

## Historical results and current code

The thesis reported high detection power for geometric-VaR and contrasts between size control and power. Those remain historical conclusions. The old empirical notebook reused a date window and replaced one plotted geometric-VaR series with another test's values plus noise. Both behaviors have been removed from the maintained code, but the historical PDF and figures are preserved as requested. New computations can therefore differ materially from the thesis.

The original accuracy code used 1%, 5%, 10% VaR while the thesis prose and table headings use 1%, 2.5%, 5%. The maintained grid follows the thesis. There is no recovered historical price snapshot, dependency lockfile, or random seed, so exact replication is not established.

## Retained methodological assumptions

- Generalized Markov tests keep the truncated-history convention near the start of a sequence. The duration polynomial keeps the original first-duration convention.
- Continuous runs uses Gaussian smoothing SD=0.001, matching Algorithm 1 despite inconsistent notation elsewhere in the thesis.
- GARCH-t quantiles retain explicit nu=6, while static Student-t uses nu=8. Fitted degrees of freedom are an optional alternative, not silently substituted.
- Geometric-VaR retains the thesis parameter bounds and chi-square(2) reference distribution. Parameters lie on a boundary under the null, and constant VaR cannot identify a and c separately. Software corrections do not resolve those inferential limitations.
- The thesis power grid retains high-rho nonstationary GARCH settings, with a warning and finite initialization. These should not be interpreted as stationary return models. The corrected geometric size routine uses stationary parameters.
- Geometric optimizer failures are counted separately; rates use all attempted repetitions and are lower bounds when failures occur. There are no redraw-until-success loops.
- Constant indicators receive no-rejection values for nonrandomized tests when there is no dependence information. Randomized runs preserves the stated randomization. Empty, nonbinary and misaligned inputs are rejected.
- Monte Carlo calibration retains the plug-in violation probability. Ties and finite-simulation correction are handled, but exact calibration under the composite null is not asserted.

The project studies risk-forecast violations, not strategy returns, transaction costs or trading profitability.
