# Black-Litterman Asset Allocation with Explicit Investor Views: detailed notes

## What it is
From-scratch Black-Litterman (BL) implementation on 8 asset-class ETFs (SPY, EFA, EEM, IWM, TLT, LQD, GLD, VNQ; yfinance, adjusted closes, 2005-01 to 2026-09, raw data in `prices_raw.csv`). Ledoit-Wolf shrunk covariance, risk aversion lambda = 2.5, tau = 0.05, equilibrium returns pi = lambda * Sigma * w_mkt, views P/Q with Idzorek-style diagonal Omega = ((1-c)/c) * diag(P tau Sigma P'), closed-form posterior. Compared against market weights, raw mean-variance (MV), and equal weight, plus a no-look-ahead walk-forward backtest. Run: `python3 black_litterman.py` (about 12 s; full log in `run_log.txt`).

## Results
**Static snapshot (latest date, 5y window, views generated from the latest momentum):**
| Portfolio | Max weight | Effective N | Weight turnover vs one quarter earlier |
|---|---|---|---|
| Market (assumed) | 0.32 | 5.62 | n/a |
| Raw MV, long-only | 0.835 (GLD) | 1.38 | 0.08 |
| Raw MV, unconstrained | 4.45 (SPY, long) with TLT -2.29, IWM -1.48 | n/a (not meaningful, weights sum far from 1) | n/a |
| BL 25% confidence, long-only | 0.386 | 3.99 | 0.42 |
| BL 50% | 0.401 | 3.53 | 0.39 |
| BL 100% | 0.353 | 2.99 | 0.44 |

Raw historical-mean MV is extreme: unconstrained it gives a 445% SPY weight with large shorts; long-only it collapses to 2 names (83% GLD). BL posterior (50%) tilts toward SPY 40%, EEM 24%, GLD 20%, LQD 16% and is far more diversified (effective N 3.5 vs 1.4).
Posterior view direction check (50% confidence): TLT expected return falls from pi 1.9% to -0.6% (bearish view); EEM 4.8% to 4.6% versus EFA 4.7% to 3.4%, so EEM moves ahead of EFA as the relative view intends.

**Walk-forward backtest (net of 2 bps):**
| Strategy | Ann. return | Vol | Sharpe | Max DD | Avg quarterly turnover |
|---|---|---|---|---|---|
| Market weights | 9.1% | 12.0% | 0.79 | -25.9% | 0.04 |
| Equal weight | 8.1% | 11.6% | 0.73 | -26.1% | 0.04 |
| Raw MV (hist means) | 8.4% | 15.6% | 0.60 | -33.7% | 0.40 |
| BL 25% | 7.9% | 10.6% | 0.77 | -25.8% | 0.37 |
| BL 50% | 6.9% | 10.3% | 0.70 | -25.8% | 0.54 |
| BL 100% | 6.0% | 11.0% | 0.58 | -28.5% | 0.74 |

**Honest result: BL does not beat the market-weight portfolio.** BL beats raw MV on Sharpe and drawdown (25% and 50% confidence) and has lower vol, but no BL variant beats market weights on return or Sharpe. More confidence in the momentum views means more turnover and worse results; the best BL setting is the least view-driven one.

**Sensitivity (backtest Sharpe, confidence 10/25/50/75/99%):** 0.80 / 0.78 / 0.71 / 0.63 / 0.58; turnover 0.20 / 0.37 / 0.54 / 0.67 / 0.75. Sharpe falls monotonically as view confidence rises. Results were identical across tau = 0.01, 0.05, 0.10, 0.25. This is expected, not a bug: with Omega proportional to tau (Idzorek-style), tau cancels in the posterior mean, so only the confidence matters. Tau would matter with a fixed, tau-independent Omega.

## Tech
Python, pandas, numpy, scipy (SLSQP), scikit-learn (Ledoit-Wolf), yfinance, matplotlib. Bayesian portfolio construction, reverse optimization, covariance shrinkage, walk-forward testing without look-ahead, turnover and transaction-cost accounting, sensitivity analysis.

## Limitations
- Market weights are an approximate assumption I set by hand from rough ETF AUM / asset-class size intuition (SPY 32, EFA 16, EEM 7, IWM 5, TLT 12, LQD 12, GLD 6, VNQ 10 %), static over time and not sourced data. Equilibrium returns and the "market" benchmark depend on it.
- Only LQD used (not HYG) to keep 8 assets. Returns treated as total returns with no risk-free deduction (rf ~0 approximation, especially imprecise in 2022+).
- Views are a simple momentum rule with arbitrary magnitudes (3%/2%/1%); not tuned, but not validated as skilled forecasts either. Momentum views performed poorly, so this tests BL mechanics, not alpha.
- Long-only, fully invested constraint applied to every optimized portfolio; that itself limits MV instability, so the unconstrained MV row is shown separately.
- Stability claim is partial: BL is much more diversified than raw MV, but its one-quarter weight turnover (0.39-0.44 static, 0.37-0.74 in the backtest) is not lower than raw MV's (0.08 static, 0.40 backtest) because momentum views flip sign.
- Backtest starts 2010 (needs a 5y window), single path, no significance testing; the market-weight benchmark is rebalanced quarterly to fixed weights. Cost model is 2 bps on traded notional only.
