# CLO Waterfall & Credit Risk Model

Extends the CLO Waterfall project with a credit-risk pricing layer: given a CLO's tranche
structure, what is the implied CDS spread for each tranche?

## What it does
- Bootstraps a hazard-rate curve from market credit spreads (`scipy.optimize.brentq`)
- Connects the CLO waterfall's loss-allocation logic directly to a CDS pricing engine
- Computes implied CDS spreads per tranche (Equity highest, AAA lowest)
- Stress-tests across Base / 2008-style shock / Severe scenarios
- Solves for the exact default rate at which each tranche's OC/IC test breaches

## Core functions
- `bootstrap_hazard_rate(market_spreads, tenors, recovery, discount_rate)`
- `get_survival_prob(hazard_rates, tenor_grid, t)`
- `get_cds_spread(hazard_rates, tenor_grid, recovery, discount_rate)`
- `get_tranche_cds_spread(tranche, default_rate, recovery_rate)`

## Data
- Loan pool & tranche structure: `clo_waterfall.py` (same seed, same structure)
- Market spreads: FRED (`BAMLC0A0CM`, `BAMLH0A1HYBB`, `BAMLH0A2HYB`, `BAMLH0A3HYC`, `SOFR`)
- Sector betas: Damodaran industry dataset (`damodarandata.csv`)

## Key assumption
FRED publishes single-point rating-bucket spreads, not a full term structure. The 1Y-10Y
curve is synthesized from each single point via `S(t) = S_5Y * (t/5)^0.35` (documented in
Step 2 of the notebook) -- this is an explicit modeling choice, not observed market data.

## Stack
Python, pandas, numpy, scipy.optimize, matplotlib

## Prerequisites
CLO waterfall project (loan pool + waterfall engine), Ridge/LASSO regularization intuition
(informs the treatment of the term-structure curve-fitting assumption).
