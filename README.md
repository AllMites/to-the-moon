# To The Moon

Idea log, Daniel x Joseph. Research on a non-LLM, news-conditioned market decision model, graded against human (and synthetic-investor) decisions, Philippines (PSE) first.

Status: shelved after feasibility, 2026-11-30. No code yet.

## Idea 01
Train a boosted-tree decision model (optionally with TypeSafe Jev for news features) on point-in-time market, macro and news data. Output buy/sell/hold and size. Grade retrospective decisions at 1y and 10y and compare to the model.

Verdict: model side feasible; human-decision data is the blocker; synthetic-archetype study acceptable for paper one; simulator contest data (Investagrams, PSE Academy) only via a data-sharing agreement.

Full write-up: [docs/idea-01-feasibility.md](docs/idea-01-feasibility.md)

## Next steps when unshelved
1. Replay engine on PSE history with real fees and tax, delisted names included.
2. Archetype investors calibrated from the bias literature.
3. Walk-forward boosted tree, 1y and 10y labels.
4. Data-sharing request to Investagrams / PSE Academy via BSP professors.

Prior art is cited in the write-up. Papers were read at abstract level only.
