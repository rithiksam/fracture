# Contributing

```
uv venv && uv pip install -e ".[dev]" --torch-backend auto
uv run --no-sync pytest
uv run --no-sync ruff check . && uv run --no-sync ruff format .
```

The web interface lives in `web/` and is committed in built form, so that `pip install` needs no
Node. After changing it:

```
cd web && npm ci && npm run build
```

For work on the interface, run `fracture serve -r results --no-open` and `npm run dev` side by side.

A few things to keep in mind:

- The engine (`src/fracture`, without `server/`) must work without the web interface.
- A perturbation must be a pure function of the saved parameters. `tests/test_perturb.py` checks
  every registered one.
- Figures show results of real runs. Do not add illustrations that look like results.
- Say "disagreement" when there is no ground truth.
