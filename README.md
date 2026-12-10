# Crypto Derivatives Market Risk Dashboard

**Gavin Chiu | Portfolio 03 | Quantitative risk research prototype**

[Interactive dashboard (GitHub Pages)](https://gavinchiu123.github.io/crypto-derivatives-risk-dashboard/) · [繁體中文](README_zh-TW.md) · [Model design log](MODEL_DESIGN_LOG.md)

> **Public edition: synthetic data only.** The dashboard illustrates risk methodology and is not a live market feed, a production system, or an investment signal. All public demo observations are independently generated; book-depth and fill scenarios are scripted. No original exchange market data or private research outputs are distributed.

## What this project demonstrates

A reproducible offline workflow for monitoring perpetual futures risk: time-aligned market features, six-factor candidate scoring, rule-based alerts, historical VaR/Expected Shortfall, liquidity stress scenarios, model diagnostics and incident review. The original research used an OKX public API workflow; the public edition uses a fictional contract and a fixed random seed to avoid redistributing exchange data. The original acquisition implementation is retained for code review, but the public CLI requires an offline input.

| Risk module | Weight | Approach |
|---|---:|---|
| Volatility | 25% | Absolute returns, realized volatility |
| Liquidity | 25% | Spread, depth, imbalance, static book sweep in original code |
| Position | 20% | Open interest change, rolling Z-score |
| Funding | 15% | Daily-equivalent settled funding, Z-score |
| Dislocation | 10% | Last/index/mark price deviations |
| Volume | 5% | Relative volume against trailing history |

Historical risk points have a maximum of 65 because historical liquidity and dislocation inputs are unavailable. Missing required inputs produce UNKNOWN rather than a zero-risk status. Weights and thresholds are research assumptions, not exchange policy or calibrated probabilities.

## Public demo results

| Check | Synthetic result | Interpretation |
|---|---:|---|
| Hourly observations | 360 | Seeded, fictional data |
| 95% VaR exceedances | 20/311 (6.43%) | Compared with a 5% target; not real-market validation |
| Historical status reconciliation | 2,520/2,520 | Same-rule implementation consistency, not independent predictive validation |
| 5M USDT sell fill | 74% | Scripted illustrative scenario; not actual execution or an order-book backtest |

VaR forecasts use earlier losses only. The synthetic fixture deliberately introduces missing open-interest observations and stress scenarios to demonstrate UNKNOWN and triggered states. The public sample includes manually specified liquidity/dislocation snapshot scores and depth/fill inputs; it does not validate the original exchange ingestion or book-sweep implementation.

## Reproduce locally (no API key, no network data)

```bash
python -m pip install -r requirements.txt
python make_demo.py --out demo_input.zip
python P03_STEP01_12.py --source demo_input.zip --out reproduced
```

Open `reproduced/step09_11/dashboard_v2.html` in your browser. The published `docs/index.html` is the pre-generated synthetic dashboard. The input is generated locally and intentionally not committed. STEP 01–08 exchange acquisition remains reference code; the public demo exercises STEP 09–11 with generated inputs. STEP 12 is documentation, not an analytical stage.

## Model limitations and next steps

- No labeled real liquidation events, independent holdout, or live monitoring; rule reconciliation is not precision/recall.
- VaR exceedances may be serially dependent; binomial inference assumes independence. ES has not been formally calibrated.
- Historical liquidity/dislocation are absent; partial and full scores are not interchangeable. Original OI availability lag was assumed, not verified.
- Synthetic liquidity figures are illustrative. Original static sweep omits replenishment, cancellations, fees and execution constraints.
- Next steps: obtain properly licensed data, extend history, validate by time period, add labeled events and evaluate alert cost and model calibration.

## Project ownership and data governance

AI-assisted research design and implementation; the portfolio author executed the workflow, reviewed results and studied risk interpretation. This repository is an independent educational project, not affiliated with an exchange. Original market datasets, raw snapshots, original dashboards, private case results and career preparation materials remain local. See [OKX API Agreement, section 9.4](https://www.okx.com/zh-hant/help/okx-api-agreement) for market-data restrictions. Do not publish exchange data without applicable permission. No license has been selected for this repository.
