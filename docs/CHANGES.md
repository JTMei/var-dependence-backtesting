# Corrections and relationship to the thesis

Updated December 10, 2026 at the author's request. The Python implementation is maintained separately from the historical thesis results. No thesis experiments were rerun, no historical result JSON was overwritten, and no thesis figure or numerical table was regenerated. Changes were prepared with AI assistance and checked with focused offline tests.

## Organization

`test_functions.py` implements the independence procedures; `var_models.py` contains the eight VaR forecasts; `empirical.py` handles dates, forecasts, calibration and plotting; `simulations.py` contains simulation definitions and result-table construction. Four notebooks call these modules rather than carrying divergent function copies. `rep.ipynb` reads the original saved results by default. The three empirical notebooks provide S&P 500 and Nasdaq walkthroughs of the shared monthly workflow; the old exploratory variants remain in Git history.

Every notebook defaults to `RUN_EXPERIMENTS = False`. With that setting, all cells execute without downloading prices, fitting empirical models or running thesis simulations. Newly requested experiments would write to `generated/`, not `figures/` or the original result JSON.

## Runtime and bookkeeping fixes

- Each monthly evaluation obtains dates and realized returns from the same monthly window. Forecast inputs exclude both the current day and future observations. Misaligned inputs now raise an error.
- Replaced the rolling 15-year download with explicit 2010-01-01 to 2020-06-01 dates, providing warm-up for the 2019–May 2020 study. This is a future-download specification, not recovery of the original snapshot; no download was made during this update.
- Model labels follow actual function order, including GJR-GARCH-Normal before GARCH-t. The lag-15 label now identifies the generalized Markov test. Power tables validate the number and order of result columns.
- Removed the plotting assignment that replaced a geometric-VaR series with another series plus random noise. Plotting uses supplied values without modifying them.
- Removed undefined `cond_sigma`, invalid DataFrame `.append` usage, geometric-vector dimension errors, unused exploratory POT helpers and duplicate/dead function definitions from the active workflows. Original versions remain in Git history.
- Geometric experiment rates divide by the number of attempted simulations, not the sample length. Optimizer failures are recorded, never redrawn or silently discarded; reported rates are lower bounds if any attempts fail.
- Randomness is explicit and seeded. Tiny fixture tests check repeatability; the original random streams and result numbers were not recreated.

## Formula-level corrections and explicit conventions

These corrections can change newly computed results. The PDF deliberately retains its original formulas and results.

| Component | Implementation decision |
| --- | --- |
| First-order Markov | Use row transition totals for conditional MLEs, and the same T-1 transitions under the null and alternative. This corrects the mismatch between total observations and transitions in the original code. |
| Numerical tails | Use chi-square survival functions rather than `1-cdf`; evaluate zero-log limits safely. |
| Runs distribution | Exact combinatorial formula with zero probability outside support, including constant sequences. Verified by enumerating every binary sequence of lengths 2–7. |
| Duration polynomial | Retain the thesis polynomial recurrence, h-1 degrees of freedom and first-duration convention. Reject invalid inputs; return no-rejection for constant indicator sequences. |
| Geometric censoring | Use a start index of -1 before observation zero. Encode right censoring as remaining nonviolations + 1 so the thesis S(d)=P(D>=d) includes every observed survival day. Retain the thesis's left-censoring convention. |
| Geometric likelihood | Re-estimate the nuisance parameter under the null on the same durations. Keep the thesis bounds on b and c, but reparameterize a to enforce valid hazards without clipping invalid probabilities. Use two deterministic starts and report optimization failure. |
| Geometric calibration | Retain the thesis's chi-square(2) approximation. Boundary calibration and non-identifiability when VaR is constant remain substantive limitations, not claims resolved by a software fix. |
| Historical simulation | Interpret R_(Tp) as a one-based nearest-rank order statistic (`ceil(T*p)`), converted correctly to Python indexing. |
| Filtered historical simulation | Implement Equations 36–37: standardize the full fitted residual series, take its order statistic, then apply the next-period conditional mean and volatility. Sorting raw returns first is not equivalent. |
| GARCH/GJR | Fit the specified innovation family and use one-step conditional volatility. Internally rescale returns for numerical stability and transform outputs back to return units. |
| Student-t quantiles | Preserve explicit original nu=8 (static t) and nu=6 (GARCH-t) in the workflow. `nu=None` is an optional separate choice to use fitted degrees of freedom; it is not selected by the notebooks. |
| MC calibration | Retain plug-in Bernoulli simulation, include ties and use `(1 + exceedances)/(N + 1)` to avoid artificial zero p-values. This does not establish exact composite-null calibration. |
| Accuracy grid | Use 1%, 2.5%, 5%, matching the thesis prose and Table 1 headings, instead of the inconsistent old code grid 1%, 5%, 10%. Historical tables are untouched. |
| Geometric null generator | Use stationary alpha=.05, beta=.85 in the corrected size routine, replacing the old alpha=.2, beta=.85. The power grid retains the thesis's piecewise alpha mapping, including its nonstationary high-rho cases, with an explicit warning and finite initialization. |

No trading strategy, new test family, or revised empirical conclusion was introduced. The tests establish selected software properties, not a statistical replication of the thesis.
