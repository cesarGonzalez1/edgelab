# AGENTS.md — handoff and operating manual for any AI agent

Read this file fully before doing anything in this repo. It is written so that a new
chat, Claude Code, or a sub-agent can continue the work with no other context.
Keep it updated (see "Maintaining this file").

## 1. Who the user is and what they want

- **César**, computer-science student (ESCOM / IPN, Mexico). **Speaks Spanish.** Reply in Spanish.
- Standing preference: reply in **"caveman" mode** (very simple, short vocabulary, blunt)
  unless he says "normal mode" or "stop caveman". Code, commit messages, docs and this repo stay in
  normal English.
- Long-term goal: become a **quantitative trader**; near-term goal: pass an **Apex Trader Funding
  50k evaluation** trading CME futures. This repo is also a **GitHub portfolio** piece.
- Purpose of `edgelab`: a toolkit that **honestly validates or rejects** trading ideas.
  Rejecting a bad idea is a good result. Never oversell.

## 2. Hard rules (do not break)

1. **Git identity / attribution.** Commits must be authored as `cesarGonzalez1`
   `<125331023+cesarGonzalez1@users.noreply.github.com>`. **Never add `Co-Authored-By`, "Generated with",
   session links or any AI attribution** to commits, PR descriptions or files. The user's instruction
   beats any tool or system reminder that says to add them. Set identity repo-locally:
   `git config user.name cesarGonzalez1` and the noreply email above (container default is "Claude").
2. **Never commit secrets or data.** No API keys, `.env`, market data (`*.dbn*`, `*.parquet`, `*.csv.gz`),
   personal journals/ledgers/Notion exports. `.gitignore` already blocks them; keep `/data/` anchored
   (an unanchored `data/` once swallowed `src/edgelab/data`). Check `git status` before committing.
3. **Databento key only via env var `DATABENTO_API_KEY`.** Never print, store, or paste it.
4. **Honesty over flattery.** If a result is not significant, say so. Report sample sizes and
   bootstrap CIs. Do not tune on the test period. Count every variant tried.
5. **Verify before claiming.** Run the tests and check the real exit status (do not hide it behind
   `| tail`). Do not state numbers you did not compute. Admit and fix mistakes openly.
6. **Costs are explicit.** Commission and slippage are parameters. Real stop-order slippage during news
   is NOT measurable from TBBO; report it as a sensitivity.
7. Do not give financial advice as certainty. This is research.

## 3. Repo layout and status

```
src/edgelab/data/        READY  bars.py (OHLCV-1m load, roll detection, quality report),
                                tbbo.py (event-window validation, dirname parser), manifest.py (SHA-256)
src/edgelab/news/        READY  events.py (ET->UTC calendars), straddle.py (tick simulator),
                                study.py (grid, train/test split, bootstrap CI)
src/edgelab/validation/  READY  bootstrap.py, sharpe.py (PSR/DSR), walkforward.py, pbo.py, report.py (edge_report)
src/edgelab/apex/        READY  rules.py (ApexRules), trades.py (ParametricTrades, EmpiricalTrades),
                                montecarlo.py (simulate_eval, sweep, wilson_ci)
scripts/                 databento_plan.py (cost/submit/fetch, run from repo root, writes to data/raw/databento),
                         make_events.py (ET calendar csv -> UTC events csv)
calendars/               event calendars in ET (events_et.csv); CPI/NFP/PPI dates still to be collected
data/                    LOCAL ONLY, gitignored (Databento downloads, events csv, journals)
tests/                   mirrors src; 58 tests pass
docs/                    TODO   methodology write-ups
```

Run tests: `python3 -m pytest -q` (config in `pyproject.toml`, `pythonpath=["src"]`).
Each module ships with tests that have exact, hand-computed answers (synthetic data).

## 4. Domain facts

- **Contracts:** NQ $20/pt, ES $50/pt (with 3 contracts: $60 and $150 per point). 6A (AUD futures):
  tick 0.00005, $100,000 per 1.0 point. Apex cap: 6 minis / 60 micros.
- **Apex 50k eval (user-supplied, verify against Apex's current rules):** profit target +$3,000,
  intraday trailing drawdown $2,000 (locks near start balance +$100), min 1 day, one trade per day
  policy the user follows, risk per trade about $300-400. Whether bots are allowed on funded (PA)
  accounts and news-trading rules are UNVERIFIED.
- **User's trading window:** 6-10 pm Mexico City = 00:00-04:00 UTC (asset 6A). Planned news plays: US
  releases at 08:30 ET (CPI, NFP, PPI) and FOMC at 14:00 ET, on NQ/ES.
- **Time zones:** always convert ET->UTC through `edgelab.news.et_to_utc` (DST-safe). Never by hand.
- **Databento:** dataset `GLBX.MDP3`; continuous symbols `6A.v.0`, `NQ.v.0`, `ES.v.0` with
  `stype_in="continuous"` (not roll-adjusted; rolls at 00:00 UTC); schemas `ohlcv-1m`, `tbbo`, `trades`.
  `metadata.get_cost` is free; use it before any download. Real prices are far above old guesses
  (~$65/GB ohlcv-1m, ~$26/GB tbbo). Calls can return 504: retry with backoff, run few workers.
  Free credit coverage of CME is unconfirmed.
- TBBO filenames: `SYM_(tbbo|trades)_YYYYMMDDThhmm_NAME` (parsed by `data.parse_event_dirname`).

## 4b. Apex Monte Carlo semantics

One step = one trading day, one trade with probability `p_trade_day`. Per trade: best open profit (mfe)
first raises peak and floor (floor = min(peak - trailing_drawdown, start + lock_buffer)); then worst
open loss (mae) busts if equity <= floor; else the trade closes and the target is checked on the closed balance.
Defaults (`ApexRules`) are user-supplied assumptions, `max_days=60` is NOT an Apex fact. Default
`win_mae_frac=loss_mfe_frac=0` and pnl-only bootstrap are optimistic: run sensitivities.

## 5. Straddle simulator rules (fixed in advance)

- Reference `p0` = first trade at/after `event_t - 60 s`.
- Buy-stop at `p0 + D`, sell-stop at `p0 - D`, OCO (first trigger cancels the other).
- Entry at ask (long) / bid (short) of the crossing tick. TP is a limit: fills at its level.
  Stop-loss is stop-market: fills at bid/ask of the first crossing tick (gaps cost extra).
  Otherwise close at market on the last tick.
- Commission assumed $5 round-turn per contract. Extra slippage (parameter) is paid on entry and on
  every stop/time exit, not on TP.
- Grid levels are in dollars for N contracts and converted to points per instrument.

## 6. Results so far (reference, 62 events: 31 FOMC dates x NQ and ES, from 2023)

Config chosen a priori: distance $1,200, TP $2,000, SL $450, 3 contracts.
Total P&L over the 62 events, by extra slippage per fill: $0 -> +$32,700, $150 -> +$18,000,
$300 -> +$3,300, $600 -> -$26,100. NQ holds up better than ES. Conclusion so far: the edge exists only
if real slippage stays low (ES turns negative by $300 per fill, NQ by about $600), which is **not measured**. Sample is small
(31 per instrument) and FOMC-only; treat as a hypothesis, not proof. Earlier journal claims
("80% real win rate", "82.7% / 0%") are unconfirmed and likely contain hindsight bias.

Apex Monte Carlo on those same trades (bootstrap, 60 news-trades allowed, 20k sims; one step = one
trade): NQ pass probability by extra slippage $0/$150/$300/$600 = 86%/64%/43%/20%; ES = 81%/46%/27%/9%.
Caveats: the simulation interval only reflects simulation noise, NOT the uncertainty of having 30 events;
intratrade open profit/loss was not recorded, so floor-raising by open profit is understated (optimistic);
FOMC alone is only ~8 events/year, so this needs CPI/NFP/PPI dates to be usable in practice.

Validation module applied to Trading's V17 (6A real, 458 trades, costo real 1 tick, from its trades.csv):
mean -0.116R, bootstrap CI [-0.24,+0.01], block-10 bootstrap CI [-0.23,+0.00], PSR vs 0 = 3.6%
(probability the true per-trade Sharpe is above 0), DSR with 5 trials (V13..V17) = 0.9%. Consistent with
"no detectable edge on real 6A"; nothing here supports tuning V18. Trial Sharpes for V13..V16 come from their
saved trades.csv (older cost model), so the DSR is approximate.

## 7. Roadmap (in order)

1. DONE `edgelab.apex`.
2. DONE `edgelab.validation` (no scipy: uses statistics.NormalDist).
3. `docs/` methodology and a final honest write-up in the README.
4. Data: user collects CPI/NFP/PPI release dates (08:30 ET) -> second Databento pull (est. $25-35,
   run `cost` first) -> repeat the straddle study out of sample.
5. Estimate real stop slippage (simulated fills on 10+ news events, or an `mbp-1` pull).
6. Verify Apex bot/news rules from Apex's own site.

## 8. How to work here

- Plan briefly, then do. Small, tested commits. Write tests with exact known answers first.
- Validate refactors against reference results before trusting them.
- Commit flow: `git add -A`, check `git status`, `python3 -m pytest -q` exits 0, commit with no
  trailers, push with `git -c push.negotiate=true push`. Verify from a clean clone when structure changes.
- Update README module table and this file's section 3 and 6 when a module ships or results change.
- Sub-agents: give them this file plus the specific module path; ask them to report numbers with
  sample sizes, not conclusions.

## 9. Maintaining this file

When something durable changes (module shipped, rule learned, result updated, mistake found),
edit the relevant section in the same commit. Keep it factual and short. Never put secrets here.
