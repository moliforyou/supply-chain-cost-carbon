# supply-chain-cost-carbon

Raw retail sales in, a cost- and carbon-aware distribution plan out, served over an API.

> **Work in progress.** Built in stages. Done so far: repo skeleton, data prep.
> The full README (sample output, how to run, limits) comes with the docs stage.

```bash
make setup   # install with uv, create .env from .env.example
make test
make lint
uv run python -m costcarbon.data   # download M5, sample 150 series, clean, validate, save Parquet
```

Design notes: [docs/DESIGN.md](docs/DESIGN.md). License: MIT.
