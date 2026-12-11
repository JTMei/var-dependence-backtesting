# Reproducibility and interpretation

This repository preserves thesis-era research logic. The full simulations and empirical analysis have not been rerun or certified. The following observations come from inspection of the supplied thesis and code; they are documented rather than silently corrected.

Cell numbers below are **zero-based** positions in the supplied notebooks; removing outputs does not change those positions.

## Empirical workflow

- **Altered plotted series:** `empirical_Data3.ipynb`, cell 11, sets `sp500LRres3D[:, 5, 7]` to `sp500LRres3D[:, 5, 4]` plus Gaussian noise. This replaces a geometric-VaR p-value series with a different test's series plus random noise. Cell 12 plots this altered array. The resulting panel must not be interpreted as computed geometric-VaR evidence. The intent of this line is unknown. Recompute from unmodified estimates before making claims based on that panel.
- **Date alignment:** cells 8 and 9 reuse `training_dates` ending in May 2020 while iterating across monthly return windows. Forecasts and realized returns can therefore refer to different dates. Each window needs its corresponding dates and strictly prior estimation history before empirical conclusions can be revalidated.
- **Undefined variable:** cell 1's `fhistoricalVaR` uses `cond_sigma` without defining it. Earlier versions contain a definition, but choosing and validating the appropriate filtered historical simulation method requires a research decision.
- **Model and test labels:** model lists in plotting cells do not match the order returned by `get_8VaR`: its fourth item is GJR-GARCH-Normal and its fifth is GARCH-t. The lag-15 generalized Markov label also incorrectly says `LRgeom`. Read computation order rather than plot labels when tracing results.
- **Moving data window:** `history(period="15y")` changes with the download date. Fix dates, price adjustment settings and an independently obtained historical snapshot before replication. No market-data snapshot was supplied.
- **Model specification:** Student's t forecast quantiles use a supplied `nu` even when fitting a Student's t GARCH model. Verify the intended thesis specification before changing this behavior. Exploratory peaks-over-threshold helpers are outside the eight-model comparison and are not validated.

## Simulation workflow

- `rep.ipynb` uses VaR levels 1%, 5%, 10% in the accuracy grid, while thesis prose describes 1%, 2.5%, 5%. Resolve this discrepancy before claiming exact replication.
- Cell 14 divides geometric-test rejection counts by sample length (`leng`), despite 2,000 simulation repetitions. These quantities are not valid rejection-rate estimates as written. That cell also uses GARCH parameters whose alpha plus beta exceeds one and redraws failed optimizations. Revisit the simulation design and report failure rates explicitly.
- The saved power JSON has seven tests in function-return order; the table-export labels in cell 10 use a different ordering. Cell 21 treats a DataFrame as a list and loops over eight entries although the geometric result vector has one value. The original notebook contains a saved `AttributeError` there and a `KeyboardInterrupt` in cell 17.
- Simulation and randomized-test seeds were not fixed in the original notebooks. The added example fixes its own seed only. It does not recover the thesis random streams.
- Full-sample quantiles in `generate_violations` are part of the simulation construction; they are not out-of-sample trading forecasts.

## Statistical implementation review

The original helpers remain unchanged. Their edge cases, likelihood construction, duration censoring, Markov transition denominators, geometric-model parameter bounds and null estimation require a dedicated statistical review before production use. `safe_log` can emit divide-by-zero warnings because NumPy evaluates both branches. Empty or degenerate violation sequences are not uniformly handled. A successful import or illustrative p-value check is not mathematical validation.

Reported high power should be considered alongside empirical size: an over-rejecting test can appear powerful without providing a fair comparison. A future revision should fix the documented defects, rerun controlled experiments, and distinguish corrected results from the thesis archive.

## Checks performed for this portfolio

- Python syntax and notebook JSON structure checked.
- Source comparison checks confirm research-code preservation apart from the documented output path.
- Saved JSON checked for 44 parameter combinations, seven finite frequencies per combination, and values in [0, 1].
- Added offline example executed against the original helper module; this is a limited runtime check, not a full replication.
- Source hashes recorded; signed documents, R materials and machine caches excluded.

Exact environment versions and check results are recorded in `VALIDATION.md` after execution. No claim is made that a clean installation of the unpinned dependency list reproduces the original Python 3.11.7 environment.
