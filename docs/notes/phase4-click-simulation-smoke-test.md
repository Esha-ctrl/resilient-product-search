# Phase 4 note: 50-query smoke test of the click simulation (2026-12-15)

**SIMULATED clicks.** Purpose: check `jobs/simulate_clicks.py` end to end on a small sample
before the full run. Its output files were not kept; they are fully reproducible, because the run is
seeded:

    uv run python -u jobs/simulate_clicks.py --limit 50

Numbers below are copied from that run's generated report (50 LTR train-split queries,
4,990 impressions, 829 clicks; served LTR `ltr-31b1e6de6efa`; PBM with eta 1.0 and
attractiveness E 0.9 / S 0.5 / C 0.15 / I 0.05).

| Sessions per query | Ranking shown | Naive NDCG@10 | IPW NDCG@10 |
|---|---|---|---|
| 10 | served | 0.7267 | 0.7131 |
| 100 | served | 0.7504 | 0.7680 |
| 1000 | served | 0.7532 | 0.7727 (= ideal 0.7727) |
| 1000 | shuffled | 0.7727 | 0.7727 |

## Analysis

- The pipeline works end to end: ranking, simulation, IPW estimate, report.
- With a fixed (served) ranking, naive click-through rate stays below the ideal order even
  with 1,000 sessions: position bias, not noise, limits it. IPW reaches the ideal order.
- With shuffled rankings there is no position bias to correct; naive and IPW agree.
- At 10 sessions per query, IPW is *worse* than naive: the 1/P(examine) weights amplify
  noise from rare clicks at low ranks. The full 3,000-query run
  ([`reports/phase4_clicks/report.md`](../../reports/phase4_clicks/report.md)) shows the same
  pattern, so the click-trained model is run both with and without IPW.
- Ranking speed (about 14 queries/s including model load) made the full 3,000-query run
  cheap (a few minutes), so no further size limit was needed.
