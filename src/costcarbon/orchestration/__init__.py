"""Orchestration: the pipeline as Dagster software-defined assets.

raw_sales -> clean_sales -> demand_forecast -> network_plan -> emissions_estimate ->
tradeoff_report. Each asset is a thin wrapper around the function of the same name in
`costcarbon.steps`, which loads its inputs, calls the core packages and writes the
output. The data-quality rules run inside clean_sales as one asset check each, and a
daily schedule refreshes everything.

    definitions.py   the assets, the checks, the job and the schedule (`defs`)
"""
