# supply-chain-cost-carbon

Raw retail sales in, a cost- and carbon-aware distribution plan out, served over an API.

> **Work in progress.** Built in stages. Done so far: repo skeleton, data prep, demand
> forecasting, network optimization.
> The full README (sample output, how to run, limits) comes with the docs stage.

The distribution network (factories, DCs, lanes, costs) is **synthetic**: generated from
a seed, with every number an assumption stated in `optimization/network.py`. The
demand is real M5 data.

```bash
make setup   # install with uv, create .env from .env.example
make test
make lint
uv run python -m costcarbon.data   # download M5, sample 150 series, clean, validate, save Parquet
uv run python -m costcarbon.forecasting   # backtest, pick a model per series, refit, save 28-day forecast
uv run python -m costcarbon.optimization  # synthetic network, choose DCs and lanes at least cost, save the plan
```

Design notes: [docs/DESIGN.md](docs/DESIGN.md). License: MIT.
