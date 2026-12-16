"""Orchestration: the pipeline as Dagster software-defined assets.

raw_sales -> clean_sales -> demand_forecast -> network_plan -> emissions_estimate ->
tradeoff_report. Each asset is a thin wrapper: load its inputs, call a function from the
core packages, persist the output. Asset checks run the data-quality rules, and a daily
schedule refreshes everything.
"""
