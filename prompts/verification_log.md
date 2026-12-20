# Verification Log
- Suite: pytest tests -q -> 21 passed (2026-12-20)
- Offline runs: dashboard.py, frontier.py, gbm.py --offline -> outputs/*.png & scorecard.xlsx
- Chile live runs: yfinance (.SN), period 2021-12-20 to 2026-12-18, RF=4.0% placeholder.
  Note: SQM-B.SN hit SQLite lock on dashboard.py (5 tickers scored); frontier.py used 6 tickers; gbm.py used FALABELLA.SN.
