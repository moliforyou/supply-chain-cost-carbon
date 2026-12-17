"""Step 5, cost vs carbon trade-off: a distribution plan at each of a few carbon prices.

Re-plans the network once per internal carbon price (USD per tonne CO2e), with that
price x the plan's emissions added to what the optimizer minimizes. Each plan is
scored by the same emissions estimate as step 4. The result is a table of cash cost
against emissions, one row per price, and a chart of it.

    sweep.py   re-plan at each price, one table row per plan
    chart.py   the table as a two-panel PNG
"""
