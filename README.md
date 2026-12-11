# Backtesting Dependence in VaR

**Simulation and Empirical Evidence from Financial Time Series Data**  
Juntao Mei · Master's thesis, Department of Statistics, University of Chicago · 2025  
Advisor: Wei Biao Wu

How can we detect when a risk model's Value-at-Risk (VaR) violations cluster over time? This project compares independence tests through Monte Carlo experiments and an empirical study of the S&P 500 during January 2019–May 2020, including the COVID-19 market shock.

The repository organizes the Python research materials accompanying my thesis. It preserves the original statistical implementations and notebook analysis, with documentation and a small offline example added for navigation. **It is a research archive with known reproduction limitations; the full thesis results have not been independently reproduced.** See [reproducibility notes](docs/REPRODUCIBILITY.md) before interpreting the archived results.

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
2. Run the short offline example below to exercise the original Markov, duration and runs implementations.
3. Explore `code/rep.ipynb` for simulation experiments and `code/empirical_Data3.ipynb` for the monthly empirical workflow, alongside the documented limitations.

```text
var-dependence-backtesting/
├── code/                    # Original Python research logic and saved power results
├── examples/                # Added offline example
├── figures/                 # Historical thesis figures; not regenerated
├── docs/                    # Research map, reproduction notes and provenance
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
```

The example compares independent and clustered synthetic violation sequences at a fixed violation count using a fixed random seed. It is a demonstration of the supplied functions, not a replication of a thesis table or a formal power study. It downloads no market data.

To inspect the original notebooks:

```bash
cd code
jupyter lab
```

Open notebooks from `code/` so `from test_functions import *` resolves. `test_functions.py` contains statistical procedures, despite its name; it is not a unit-test suite. Do not use “Run All” as a verified reproduction recipe: empirical and geometric simulation sections need the repairs identified in the reproduction notes. Notebook outputs were cleared for readable diffs and smaller files; their research logic was preserved except for one portable figure-output path.

## Data and research materials

Empirical notebooks request Yahoo Finance data through `yfinance` using a rolling `period="15y"`. No historical price snapshot or dependency lockfile was supplied. A new download can differ from the thesis data and will not recreate its original observation window automatically. The saved `code/ptest_results.json` contains simulation rejection frequencies, not market prices. Its schema is described in the research map.

Figures are retained as historical artifacts rather than advertised as validated outputs. The signed thesis PDF, administrative exam forms, unused R files, caches and the truncated `data.json` file are omitted. No open-source license has been assigned; this repository does not grant a separate license to third-party data or cited research.

## References

The full bibliography is in the thesis. Principal methods represented here include Christoffersen (1998), *Evaluating Interval Forecasts*; Pajhede (2017), *Backtesting Value-at-Risk: A Generalized Markov Test*; Candelon et al. (2011), *Backtesting Value-at-Risk: A GMM Duration-Based Test*; Pelletier and Wei (2016), *The Geometric-VaR Backtesting Method*; and Małecka (2024), *New Runs-Based Approach to Testing Value at Risk Forecasts*. The contribution of this thesis is the comparative simulation and empirical study, not invention of these existing tests.

