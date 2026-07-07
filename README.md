# Structured Credit Risk Model

Extends the CLO Waterfall project with a credit-risk pricing layer: given a CLO's tranche
structure, what is the implied CDS spread for each tranche?

> If I had to buy or sell credit protection on each CLO tranche, what spread would be fair?

## What it does
- Bootstraps a hazard-rate curve from market credit spreads (`scipy.optimize.brentq`)
- Connects the CLO waterfall's loss-allocation logic directly to a CDS pricing engine
- Computes implied CDS spreads per tranche (Equity highest, AAA lowest)
- Stress-tests across Base / 2008-style shock / Severe scenarios
- Solves for the exact default rate at which each tranche's OC/IC test breaches
- Visualizes the credit spread term structure, stressed cashflow waterfall, and a
  default-rate x recovery-rate spread heatmap per tranche

## Repo contents
```
.
├── Structured_Credit_Risk_Model.ipynb   # main notebook (run this)
├── clo_waterfall.py                     # original CLO waterfall project (loan pool + waterfall engine)
├── damodarandata.csv                    # Damodaran sector beta data (used for loan sector correlation)
└── README.md
```

## Core functions
- `bootstrap_hazard_rate(market_spreads, tenors, recovery, discount_rate)` — sequential
  CDS bootstrap for a piecewise-constant hazard curve
- `get_survival_prob(hazard_rates, tenor_grid, t)` — survival probability under that curve
- `get_cds_spread(hazard_rates, tenor_grid, recovery, discount_rate)` — forward-prices a
  par CDS spread from a hazard curve
- `get_tranche_cds_spread(tranche, default_rate, recovery_rate)` — implied CDS spread for
  a single CLO tranche, derived from the waterfall's own loss allocation

## Data sources
- Loan pool & tranche structure: `clo_waterfall.py` (same seed, same structure)
- Market spreads: FRED (`BAMLC0A0CM`, `BAMLH0A1HYBB`, `BAMLH0A2HYB`, `BAMLH0A3HYC`, `SOFR`)
- Sector betas: Damodaran industry dataset (`damodarandata.csv`)

## Key modeling assumption
FRED publishes single-point rating-bucket spreads, not a full term structure. The notebook
synthesizes a 1Y–10Y curve from each single point via `S(t) = S_5Y · (t/5)^0.35` (documented
in Step 2 of the notebook). This is an explicit modeling choice, not observed market data.

## Setup

```bash
pip install numpy pandas scipy matplotlib fredapi jupyter notebook
```

The notebook makes live calls to the FRED API (Step 1), so you need internet access and a
[FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) — one is already included
in the notebook for convenience, but consider swapping in your own via an environment
variable if you plan to keep this repo public for a while.

## Run

```bash
jupyter notebook Structured_Credit_Risk_Model.ipynb
```
Then **Run All**. `damodarandata.csv` must be in the same directory the notebook is launched
from.

## Stack
Python, pandas, numpy, scipy.optimize, matplotlib

## Prerequisites
CLO waterfall project (loan pool + waterfall engine), Ridge/LASSO regularization intuition
(informs the treatment of the term-structure curve-fitting assumption).

## Security note
This repo's FRED API key is hardcoded in the notebook for convenience. If you fork or reuse
this project long-term, replace it with `os.environ['FRED_API_KEY']` and keep the actual key
out of version control.
