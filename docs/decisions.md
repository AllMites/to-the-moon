# Decisions

Record the rule and the why. Newest last.

1. **Python 3.11 + uv + polars + LightGBM.** Daily bars, long-only, small data: a hand-written loop beats a backtest framework (feasibility doc section 10).
2. **Own replay engine, no third-party contest sites.** Legal, time-lapsable, point-in-time by construction.
3. **Paper 1 = synthetic archetypes only.** Real contest data is paper 2, needs a data-sharing agreement via BSP professors.
4. **Fees and tax in `config/fees.toml`, never hardcoded.** Current PSE rates must be confirmed with the professors (HUMAN.md task 1).
5. **News features classical by default.** TypeSafe Jev is an optional adapter, off unless access arrives; its training cutoff is unknown so it is excluded from the headline result.
6. **Sizing is code (fractional Kelly or vol target) on top of model probability, not learned.**
7. **Walk-forward with purge and embargo only. Hold out whole archetypes and whole years.**
8. **Delisted names included.** Survivorship bias is a stated risk.
9. **Data source flag (open):** free PSE history with delisted names is not confirmed. Lane D reports what exists (PSE EDGE exports, yfinance `.PS`, other) and what is missing; if delisted data is unobtainable, paper states the bias and bounds it.
