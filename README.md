# Backtesting Dependence in VaR

**Simulation and Empirical Evidence from Financial Time Series Data**  
Juntao Mei · Master's thesis, Department of Statistics, University of Chicago · 2025  
Advisor: Wei Biao Wu

How can we detect when a risk model's Value-at-Risk (VaR) violations cluster over time? This project compares independence tests through Monte Carlo experiments and an empirical study of the S&P 500 during January 2019–May 2020, including the COVID-19 market shock.

This repository contains the thesis research, maintained Python modules, and companion Jupyter notebooks. Implementation issues have been corrected while retaining the thesis's test families and model conventions. **The historical thesis results have not been rerun or replaced.** The code is checked with focused offline tests; that is not a replication of the experiments.

[Read the unsigned thesis](thesis/thesis_unsigned.pdf) · [Code corrections](docs/CHANGES.md) · [Validation](docs/VALIDATION.md)

## Research question and approach

A VaR model forecasts a lower-tail return threshold. The violation indicator is `I_t = 1{R_t < VaR_t}`. An independence backtest asks whether these violations occur independently over time: clustered violations can reveal a risk model that responds inadequately to changing volatility.

The thesis compares:

| Family | Procedures |
| --- | --- |
| Markov | First-order likelihood-ratio test and generalized tests with lags 5, 10 and 15 |
| Duration | Orthogonal-polynomial and geometric-VaR tests |
| Runs | Discrete and continuous randomized runs-based tests |

The simulation work examines empirical size under independent Bernoulli violations and power against clustering generated using GARCH returns. The empirical notebooks evaluate normal, Student's t, GARCH, GJR-GARCH, historical simulation, and filtered historical simulation VaR forecasts. The principal thesis application is the S&P 500; notebooks also contain exploratory Nasdaq analysis.

## Thesis findings and interpretation

The thesis reports differences in finite-sample size control and sensitivity to clustered violations, with strong detection power for geometric-VaR and useful sensitivity from generalized Markov tests. It also discusses the size-control advantages of the continuous runs-based approach. These are **reported thesis conclusions**, not newly verified results: size distortions, implementation issues, and an altered plotting series mean that the archived empirical rankings should not be treated as confirmed evidence. Details are recorded in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

This work demonstrates financial time-series analysis, simulation design, likelihood-based inference, numerical optimization, and critical evaluation of risk forecasts. The backtesting here evaluates **risk-model violations**; it does not measure trading returns, transaction costs, or investment-strategy profitability.

## Start here

1. Read [the research map](docs/RESEARCH_MAP.md) for the connection between the thesis and each file.
2. Run the short offline example below to exercise the maintained Markov, duration and runs implementations.
3. Explore `code/rep.ipynb` for simulation experiments and `code/empirical_Data3.ipynb` for the monthly empirical workflow, alongside the documented limitations.

```text
var-dependence-backtesting/
├── code/                    # Python modules, notebook walkthroughs and saved results
├── examples/                # Added offline example
├── figures/                 # Historical thesis figures; not regenerated
├── docs/                    # Research map, corrections and provenance
├── tests/                   # Focused offline unit/regression tests
├── thesis/                  # Unsigned PDF and buildable LaTeX source
├── requirements.txt
└── README.md
```

## Setup and offline example

The source notebooks record Python 3.11.7. Use Python 3.11 or 3.12 in a separate environment. Dependencies below are inferred from imports, not a recovered historical lockfile.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/independence_demo.py
python -m unittest discover -s tests -v
```

The example compares independent and clustered synthetic violation sequences at a fixed violation count using a fixed random seed. It is a demonstration of the supplied functions, not a replication of a thesis table or a formal power study. It downloads no market data.

To use the companion notebooks:

```bash
cd code
jupyter lab
```

All four notebooks were executed with **`RUN_EXPERIMENTS=False`**, their default. In that mode, the simulation notebook reads the historical result JSON and all experiment/data-download cells are skipped. The `.py` modules can be imported independently. `test_functions.py` contains statistical procedures; the actual test suite is in `tests/`.

| Python module | Purpose | Notebook |
| --- | --- | --- |
| `code/test_functions.py` | Markov, duration and runs independence tests | All notebooks |
| `code/var_models.py` | Eight VaR forecast models | Empirical notebooks |
| `code/empirical.py` | Aligned monthly evaluation and plotting | `empirical_Data3.ipynb` (main S&P 500), `empirical_Data.ipynb` (companion), `empirical_Data2.ipynb` (Nasdaq) |
| `code/simulations.py` | Size/power definitions and table construction | `rep.ipynb` |

## Data and research materials

The maintained empirical workflow specifies fixed dates and strictly prior estimation windows. No market-data snapshot was supplied and no new market data were downloaded for this update. Setting `RUN_EXPERIMENTS=True` would explicitly request new calculations; their output goes to `generated/`, separate from historical artifacts.

`code/ptest_results.json` and every PNG under `figures/` remain byte-for-byte unchanged. They are historical results, not outputs of the corrected code. The unsigned thesis was compiled from the author's supplied LaTeX ZIP with the approval page removed; its body, tables, figures, data and conclusions were preserved. Original Python versions remain available in Git history.

The signed thesis PDF, exam forms, unused R code, caches and truncated `data.json` remain excluded. No open-source license has been assigned.

## References

The full bibliography is in the thesis. Principal methods represented here include Christoffersen (1998), *Evaluating Interval Forecasts*; Pajhede (2017), *Backtesting Value-at-Risk: A Generalized Markov Test*; Candelon et al. (2011), *Backtesting Value-at-Risk: A GMM Duration-Based Test*; Pelletier and Wei (2016), *The Geometric-VaR Backtesting Method*; and Małecka (2024), *New Runs-Based Approach to Testing Value at Risk Forecasts*. The contribution of this thesis is the comparative simulation and empirical study, not invention of these existing tests.
