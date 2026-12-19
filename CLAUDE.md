# Project notes for Claude Code

- Python 3.11+, package code in `src/passcast/`, tests in `tests/`. Managed with uv: `uv sync`, `uv add <pkg>`, and run `uv run pytest` before committing. Commit `uv.lock`.
- Goal and data plan are in README.md. Restriction levels are defined once in `src/passcast/labels.py` (`parse_restriction`); reuse that, don't re-parse text elsewhere.
- Pass metadata (IDs, coordinates, elevations) lives in `src/passcast/passes.py`.
- Raw data goes in `data/raw/` (git-ignored except the pass log, which is committed by the logger workflow). Derived data in `data/processed/`.
- Never commit the WSDOT access code; it comes from the `WSDOT_ACCESS_CODE` env var / GitHub secret.
- Evaluate with splits by winter season, never random row splits (hours within a storm are highly correlated).
- Times: store everything in UTC; convert to America/Los_Angeles only for display.
