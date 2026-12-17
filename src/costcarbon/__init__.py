"""costcarbon: from raw sales to a cost- and carbon-aware distribution plan.

The pipeline, in the order data flows through it:

    data           M5 sales  -> clean, validated daily sales (Parquet)
    forecasting    sales     -> 28-day demand forecast per store and item
    optimization   forecast  -> which distribution centers to open and what to ship where
    emissions      plan      -> kg CO2e for transport and for purchased goods
    tradeoff       network   -> a plan at each of several carbon prices: cost vs t CO2e
    steps          each step's file I/O: read its inputs, call the core, write its outputs
    orchestration  wires the steps into Dagster assets on a daily schedule
    serving        loads the saved artifacts and answers /forecast and /plan over HTTP

The five core packages are plain functions over DataFrames and dataclasses. They import
neither Dagster nor Ray. Orchestration and serving are thin shells around them, so each
step can be tested, run in a notebook, or moved to another orchestrator without a rewrite.
docs/DESIGN.md explains that choice.
"""
