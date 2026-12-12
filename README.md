# edgelab

A small research toolkit whose job is to **reject** trading ideas honestly, not to
sell them. It grew out of discretionary and systematic work on CME futures
(6A, NQ, ES) and a prop-firm evaluation (Apex 50k).

> Status: early. The structure is in place; modules are being added one at a time,
> each with tests and a written methodology. Nothing here is investment advice.

## Principles

1. **Negative results come first.** If a strategy has no measurable edge after costs,
   the README says so.
2. **Hypotheses are fixed before looking at results.** Every variant tried is counted
   (multiple-testing control).
3. **Train/test by date, never random.** Parameters chosen on the past, judged on the future.
4. **Costs and slippage are explicit parameters**, not afterthoughts. When data cannot
   measure something (e.g. real stop-order slippage), the result is reported as a
   sensitivity, not as a point estimate.
5. **Small samples are labelled as such**, with bootstrap confidence intervals.

## Planned modules

| Module | Purpose |
|---|---|
| `edgelab.data` | **Ready.** Quality report and roll detection for OHLCV-1m, TBBO event-window validation, SHA-256 manifests |
| `edgelab.news` | **Ready.** Event study around scheduled news (FOMC, CPI, NFP...) and a tick-level straddle simulator (ET→UTC calendars, OCO stops, slippage sensitivity, train/test grid, bootstrap CI) |
| `edgelab.validation` | **Ready.** iid/block/paired bootstrap CIs, Probabilistic and Deflated Sharpe, walk-forward splits (rolling, expanding, embargo, by calendar), Probability of Backtest Overfitting (CSCV), one-call `edge_report` |
| `edgelab.apex` | **Ready.** Monte Carlo of prop-firm rules: trailing drawdown that counts open profit, lock, target, day limits; parametric or bootstrap trades; win-rate x reward:risk sweeps; checked against an exact dynamic-programming solution |

## Data

Market data is **not** included. Databento's licence does not allow redistribution, so
this repository ships scripts to download it with your own account. Personal trading
journals are also excluded (see `.gitignore`).

## Install

```
python -m venv venv && source venv/bin/activate
pip install -e ".[dev,databento]"
pytest
```

## License

MIT. See `LICENSE`.
